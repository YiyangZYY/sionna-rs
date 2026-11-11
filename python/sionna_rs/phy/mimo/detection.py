"""MIMO channel detectors: Linear, Maximum-Likelihood, K-Best, EP, and MMSE-PIC.

Follows `sionna/phy/mimo/detection.py` in Sionna 2.2.1:
- `LinearDetector` (kind a, plain PyTorch): wraps an equalizer + demapper.
- `MaximumLikelihoodDetector`, `KBestDetector`, `EPDetector`, `MMSEPICDetector`
  (kind b): readable PyTorch reference here, accelerated by Rust CPU and CUDA
  (`cutile-rs`) kernels in `src/phy/mimo/` when no gradients are required.
"""

from collections.abc import Callable
import math
import warnings

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs._ops.phy import mimo as _mimo_ops
from sionna_rs.phy.mapping import (
    Constellation,
    Demapper,
    LLRs2SymbolLogits,
    PAM2QAM,
    SymbolDemapper,
    SymbolInds2Bits,
    SymbolLogits2LLRs,
    SymbolLogits2Moments,
)
from sionna_rs.phy.mapping.constellation import check_or_create
from sionna_rs.phy.mimo.equalization import lmmse_equalizer, mf_equalizer, zf_equalizer
from sionna_rs.phy.mimo.utils import (
    List2LLR,
    List2LLRSimple,
    complex2real_channel,
    complex2real_matrix,
    complex2real_vector,
    real2complex_vector,
    whiten_channel,
)

__all__ = [
    "LinearDetector",
    "MaximumLikelihoodDetector",
    "KBestDetector",
    "EPDetector",
    "MMSEPICDetector",
]


def _real_dtype(dtype: torch.dtype) -> torch.dtype:
    if dtype == torch.complex128:
        return torch.float64
    if dtype == torch.complex64:
        return torch.float32
    return dtype


def _needs_grad(*tensors: Tensor | None) -> bool:
    return torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in tensors
    )


class LinearDetector(nn.Module):
    """Combines a MIMO linear equalizer (`"lmmse"`, `"zf"`, `"mf"`, or custom)
    with a `Demapper` or `SymbolDemapper`."""

    def __init__(
        self,
        equalizer: str | Callable,
        output: str,
        demapping_method: str,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        self._output = output
        self._hard_out = hard_out

        if isinstance(equalizer, str):
            eq_map = {
                "lmmse": lmmse_equalizer,
                "zf": zf_equalizer,
                "mf": mf_equalizer,
            }
            if equalizer not in eq_map:
                raise ValueError("equalizer must be one of: 'lmmse', 'zf', 'mf'")
            self._equalizer = eq_map[equalizer]
        else:
            self._equalizer = equalizer

        if output not in ("bit", "symbol"):
            raise ValueError("output must be one of: 'bit', 'symbol'")
        if demapping_method not in ("app", "maxlog"):
            raise ValueError("demapping_method must be one of: 'app', 'maxlog'")

        self._constellation = check_or_create(
            constellation_type, num_bits_per_symbol, constellation, dtype, device
        )
        c_dtype = self._constellation().dtype
        if output == "bit":
            self._demapper = Demapper(
                demapping_method,
                constellation=self._constellation,
                hard_out=hard_out,
                dtype=c_dtype,
                device=device,
            )
        else:
            self._demapper = SymbolDemapper(
                constellation=self._constellation,
                hard_out=hard_out,
                dtype=c_dtype,
                device=device,
            )

    def forward(self, y: Tensor, h: Tensor, s: Tensor) -> Tensor:
        x_hat, no_eff = self._equalizer(y, h, s)
        z = self._demapper(x_hat, no_eff)
        if self._output == "bit":
            num_streams = h.shape[-1]
            k = self._constellation.num_bits_per_symbol
            z = z.reshape(*z.shape[:-1], num_streams, k)
        return z


class MaximumLikelihoodDetector(nn.Module):
    """MIMO maximum-likelihood (ML) detector (exact APP or max-log, with optional prior)."""

    def __init__(
        self,
        output: str,
        demapping_method: str,
        num_streams: int,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
        **_kwargs,
    ) -> None:
        super().__init__()
        if output not in ("bit", "symbol"):
            raise ValueError("output must be one of: 'bit', 'symbol'")
        if demapping_method not in ("app", "maxlog"):
            raise ValueError("demapping_method must be one of: 'app', 'maxlog'")

        self._output = output
        self._demapping_method = demapping_method
        self._num_streams = int(num_streams)
        self._hard_out = hard_out
        self._constellation = check_or_create(
            constellation_type, num_bits_per_symbol, constellation, dtype, device
        )

        # Lazily populated tables for the PyTorch reference path only, so
        # large (P^S) problems using the O(1)-memory Rust/CUDA engine never OOM.
        self._ref_tables_built = False
        self._vecs_ind_flat: Tensor | None = None
        self._c_table: Tensor | None = None

        if output == "bit":
            k = self._constellation.num_bits_per_symbol
            self._logits2llr = SymbolLogits2LLRs(
                method=demapping_method,
                num_bits_per_symbol=k,
                hard_out=hard_out,
                device=device,
            )
            self._llrs2logits = LLRs2SymbolLogits(
                num_bits_per_symbol=k,
                hard_out=False,
                device=device,
            )

    @property
    def constellation(self) -> Constellation:
        return self._constellation

    def _ensure_ref_tables(self, device: torch.device) -> tuple[Tensor, Tensor]:
        if not self._ref_tables_built or self._vecs_ind_flat.device != device:
            num_points = self._constellation.num_points
            s = self._num_streams
            grid = torch.meshgrid(
                *[torch.arange(num_points, device=device) for _ in range(s)],
                indexing="ij",
            )
            vecs_ind = torch.stack([g.reshape(-1) for g in grid], dim=-1)  # [P^S, S]
            c_cols = []
            for p in range(num_points):
                per_s = [torch.nonzero(vecs_ind[:, j] == p, as_tuple=False).flatten() for j in range(s)]
                c_cols.append(torch.stack(per_s, dim=-1))
            c = torch.stack(c_cols, dim=-1)  # [P^(S-1), S, P]
            self._vecs_ind_flat = vecs_ind
            self._c_table = c
            self._ref_tables_built = True
        return self._vecs_ind_flat, self._c_table

    def _ml_logits_torch(
        self,
        y: Tensor,
        h: Tensor,
        prior_logits: Tensor | None,
    ) -> Tensor:
        """Readable PyTorch reference: computes per-stream symbol logits `[..., S, P]`
        from whitened `(y, h)` and optional symbol `prior_logits` `[..., S, P]`."""
        points = self._constellation().to(dtype=h.dtype, device=h.device)
        vecs_ind, c = self._ensure_ref_tables(h.device)
        vecs = points[vecs_ind]  # [P^S, S]

        # h @ vecs^T: [..., M, S] @ [S, P^S] -> [..., M, P^S]
        hx = torch.matmul(h, vecs.T)
        diff = y.unsqueeze(-1) - hx  # [..., M, P^S]
        exponents = -(diff.real.square() + diff.imag.square()).sum(dim=-2)  # [..., P^S]

        if prior_logits is not None:
            # prior_logits: [..., S, P] -> gather along P for each stream and sum
            p_gather = torch.zeros_like(exponents)
            for j in range(self._num_streams):
                p_gather = p_gather + prior_logits[..., j, vecs_ind[:, j]]
            exponents = exponents + p_gather

        exp = exponents.index_select(-1, c.reshape(-1)).reshape(*exponents.shape[:-1], *c.shape)
        if self._demapping_method == "app":
            return torch.logsumexp(exp, dim=-3)
        return exp.max(dim=-3).values

    def _ml_logits(self, y: Tensor, h: Tensor, prior_logits: Tensor | None) -> Tensor:
        points = self._constellation().to(dtype=h.dtype, device=h.device)
        if not _needs_grad(y, h, prior_logits, points) and _mimo_ops.runs(y):
            # On GPU at small batch sizes, cuBLAS GEMM over all P^S candidates
            # saturates more SMs than the per-row kernel while staying small in memory.
            total_vecs = self._constellation.num_points ** self._num_streams
            batch = math.prod(y.shape[:-1])
            use_gemm = y.device.type == "cuda" and total_vecs <= 1024 and batch * total_vecs <= 1_000_000
            if not use_gemm:
                return _mimo_ops.ml_logits(
                    y, h, points, prior_logits, self._demapping_method == "maxlog"
                )
        return self._ml_logits_torch(y, h, prior_logits)

    def forward(
        self,
        y: Tensor,
        h: Tensor,
        s: Tensor,
        prior: Tensor | None = None,
    ) -> Tensor:
        prior_logits = prior
        if prior is not None and self._output == "bit":
            prior_logits = self._llrs2logits(prior)

        yw, hw = whiten_channel(y, h, s, return_s=False)
        logits = self._ml_logits(yw, hw, prior_logits)

        if self._output == "bit":
            return self._logits2llr(logits)
        if self._hard_out:
            return logits.argmax(dim=-1).to(torch.int32)
        return logits


class KBestDetector(nn.Module):
    """MIMO K-Best tree-search detector (complex or real-valued representation)."""

    def __init__(
        self,
        output: str,
        num_streams: int,
        k: int,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        use_real_rep: bool = False,
        list2llr: List2LLR | None = None,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if output not in ("bit", "symbol"):
            raise ValueError("output must be one of: 'bit', 'symbol'")
        if constellation is None:
            if constellation_type is None or num_bits_per_symbol is None:
                raise ValueError(
                    "Provide either constellation or constellation_type and num_bits_per_symbol."
                )
        elif constellation_type is not None or num_bits_per_symbol is not None:
            raise ValueError(
                "Provide either constellation or constellation_type and num_bits_per_symbol."
            )

        self._output = output
        self._hard_out = hard_out
        self._use_real_rep = use_real_rep
        self._rdtype = _real_dtype(constellation().dtype if constellation is not None else dtype)

        if use_real_rep:
            ctype = constellation_type if constellation is not None or constellation_type else None
            if constellation is not None and constellation.constellation_type != "qam":
                raise ValueError("Only QAM can be used for the real-valued representation")
            if constellation_type is not None and constellation_type != "qam":
                raise ValueError("Only QAM can be used for the real-valued representation")

            self._num_streams = 2 * int(num_streams)
            nb = (constellation.num_bits_per_symbol if constellation is not None else num_bits_per_symbol) // 2
            self._num_bits_per_symbol = nb
            pam_raw = Constellation("pam", nb, normalize=False, dtype=torch.complex128, device=device)().real
            pam_pts = (pam_raw / (pam_raw.std().item() * math.sqrt(2.0))).to(self._rdtype)
            self.register_buffer("_points", pam_pts, persistent=False)
            self._pam2qam = PAM2QAM(2 * nb, hard_in_out=True, device=device)
        else:
            self._num_streams = int(num_streams)
            c = check_or_create(constellation_type, num_bits_per_symbol, constellation, dtype, device)
            self._constellation_obj = c
            self.register_buffer("_points", c().clone(), persistent=False)
            self._num_bits_per_symbol = c.num_bits_per_symbol

        self._num_symbols = int(self._points.shape[0])
        max_k = self._num_symbols ** self._num_streams
        self._k = min(int(k), max_k)
        if self._k < k:
            warnings.warn(
                f"KBestDetector: k={k} exceeds maximum {max_k}; clamped to {self._k}.",
                UserWarning,
                stacklevel=2,
            )

        self._num_paths = [1] + [
            min(self._k, self._num_symbols ** l) for l in range(1, self._num_streams + 1)
        ]

        if output == "bit":
            if not hard_out:
                self._list2llr = (
                    List2LLRSimple(self._num_bits_per_symbol, device=device)
                    if list2llr is None
                    else list2llr
                )
            else:
                n_bits = 2 * self._num_bits_per_symbol if use_real_rep else self._num_bits_per_symbol
                self._symbolinds2bits = SymbolInds2Bits(n_bits, dtype=self._rdtype, device=device)
        elif not hard_out:
            raise ValueError("Soft-symbols are not supported for KBestDetector.")

    @property
    def list2llr(self) -> List2LLR:
        return self._list2llr

    @list2llr.setter
    def list2llr(self, value: List2LLR) -> None:
        if not isinstance(value, List2LLR):
            raise TypeError("`list2llr` must be an instance of List2LLR.")
        self._list2llr = value

    def _preprocessing(self, y: Tensor, h: Tensor, s: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        if self._use_real_rep:
            y, h, s = complex2real_channel(y, h, s)

        y, h = whiten_channel(y, h, s, return_s=False)

        h_norm = (h.abs() ** 2).sum(dim=-2)
        column_order = h_norm.argsort(dim=-1, descending=True)
        h = torch.gather(h, -1, column_order.unsqueeze(-2).expand_as(h))

        g = h.mH @ h
        hty = (h.mH @ y.unsqueeze(-1)).squeeze(-1)
        L, _ = torch.linalg.cholesky_ex(g, check_errors=False)
        r = L.mH
        y_tilde = torch.linalg.solve_triangular(L, hty.unsqueeze(-1), upper=False).squeeze(-1)
        return y_tilde, r, column_order

    def _kbest_search_torch(self, y: Tensor, r: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        """Readable PyTorch reference for the K-Best tree search on `[B, S]` `y` and `[B, S, S]` `r`."""
        batch_size = y.shape[0]
        points = self._points.to(dtype=y.dtype, device=y.device)
        rdtype = _real_dtype(y.dtype)

        dists = torch.zeros(batch_size, 1, dtype=rdtype, device=y.device)
        path_syms = torch.empty(batch_size, 1, 0, dtype=y.dtype, device=y.device)
        path_inds = torch.empty(batch_size, 1, 0, dtype=torch.int64, device=y.device)

        for stream in range(self._num_streams):
            stream_ind = self._num_streams - 1 - stream
            num_paths_next = self._num_paths[stream + 1]

            y_s = y[:, stream_ind]  # [B]
            r_row = r[:, stream_ind, stream_ind:].flip(-1)  # [B, stream+1]

            if stream > 0:
                partial = (r_row[:, :-1].unsqueeze(1) * path_syms).sum(dim=-1)  # [B, P]
            else:
                partial = torch.zeros(batch_size, 1, dtype=y.dtype, device=y.device)

            new_contrib = r_row[:, -1:] * points.unsqueeze(0)  # [B, M]
            residuals = y_s[:, None, None] - partial.unsqueeze(-1) - new_contrib.unsqueeze(1)
            deltas = (
                residuals.real.square() + residuals.imag.square()
                if residuals.is_complex()
                else residuals.square()
            )
            all_dists_flat = (dists.unsqueeze(-1) + deltas).reshape(batch_size, -1)

            _, topk_idx = torch.topk(-all_dists_flat, k=num_paths_next, dim=-1, sorted=True)
            path_idx = topk_idx // self._num_symbols
            sym_idx = topk_idx % self._num_symbols

            dists = torch.gather(all_dists_flat, 1, topk_idx)
            new_syms = points[sym_idx].unsqueeze(-1)
            new_inds = sym_idx.unsqueeze(-1)

            if stream > 0:
                sel_syms = torch.gather(path_syms, 1, path_idx.unsqueeze(-1).expand(-1, -1, stream))
                sel_inds = torch.gather(path_inds, 1, path_idx.unsqueeze(-1).expand(-1, -1, stream))
                path_syms = torch.cat([sel_syms, new_syms], dim=-1)
                path_inds = torch.cat([sel_inds, new_inds], dim=-1)
            else:
                path_syms = new_syms
                path_inds = new_inds

        return dists, path_syms.flip(-1), path_inds.flip(-1)

    def _kbest_search(self, y: Tensor, r: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        points = self._points.to(dtype=y.dtype, device=y.device)
        if not _needs_grad(y, r, points) and _mimo_ops.runs(y):
            dists, path_inds = _mimo_ops.kbest_search(y, r, points, self._k)
            path_syms = points[path_inds.to(torch.long)]
            return dists, path_syms, path_inds.to(torch.int64)
        return self._kbest_search_torch(y, r)

    @staticmethod
    def _unsort(column_order: Tensor, tensor: Tensor, transpose: bool = True) -> Tensor:
        unsort_inds = column_order.argsort(dim=-1)
        if transpose:
            tensor = tensor.transpose(-1, -2)
        tensor = torch.gather(tensor, -2, unsort_inds.unsqueeze(-1).expand_as(tensor))
        if transpose:
            tensor = tensor.transpose(-1, -2)
        return tensor

    def forward(self, y: Tensor, h: Tensor, s: Tensor) -> Tensor:
        if h.shape[-2] < h.shape[-1]:
            raise ValueError("The number of receive antennas cannot be smaller than the number of streams")

        batch_shape = list(y.shape[:-1])
        if len(batch_shape) == 0:
            y, h, s = y.unsqueeze(0), h.unsqueeze(0), s.unsqueeze(0)
        elif len(batch_shape) > 1:
            n_b = math.prod(batch_shape)
            y = y.reshape(n_b, *y.shape[-1:])
            h = h.reshape(n_b, *h.shape[-2:])
            s = s.reshape(n_b, *s.shape[-2:])

        y_p, r, column_order = self._preprocessing(y, h, s)
        dists, path_syms, path_inds = self._kbest_search(y_p, r)

        if self._hard_out:
            path_inds = self._unsort(column_order, path_inds)
            hard_dec = path_inds[:, 0, :]
            if self._use_real_rep:
                half = self._num_streams // 2
                hard_dec = self._pam2qam(hard_dec[..., :half], hard_dec[..., half:])
            else:
                hard_dec = hard_dec.to(torch.int32)
            if self._output == "bit":
                hard_dec = self._symbolinds2bits(hard_dec).to(_real_dtype(y.dtype))
            out = hard_dec
        else:
            llr = self._list2llr(y_p, r, dists, path_inds.to(torch.int32), path_syms)
            llr = self._unsort(column_order, llr, transpose=False)
            if self._use_real_rep:
                half = self._num_streams // 2
                llr = torch.stack([llr[:, :half], llr[:, half:]], dim=-1).reshape(
                    -1, half, 2 * self._num_bits_per_symbol
                )
            out = llr

        if len(batch_shape) == 0:
            return out.squeeze(0)
        if len(batch_shape) > 1:
            return out.reshape(*batch_shape, *out.shape[1:])
        return out


class EPDetector(nn.Module):
    """MIMO Expectation Propagation (EP) detector for square QAM constellations."""

    def __init__(
        self,
        output: str,
        num_bits_per_symbol: int,
        hard_out: bool = False,
        l: int = 10,
        beta: float = 0.9,
        dtype: torch.dtype = torch.float32,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if output not in ("bit", "symbol"):
            raise ValueError("output must be one of: 'bit', 'symbol'")
        if l < 1:
            raise ValueError("l must be a positive integer")
        if not 0.0 <= beta <= 1.0:
            raise ValueError("beta must be in [0, 1]")

        self._output = output
        self._hard_out = hard_out
        self._l = int(l)
        self._beta = float(beta)
        self._num_bits_per_pam = int(num_bits_per_symbol) // 2

        if output == "symbol":
            self._pam2qam = PAM2QAM(num_bits_per_symbol, hard_in_out=hard_out, device=device)
        else:
            self._symbollogits2llrs = SymbolLogits2LLRs(
                "maxlog", self._num_bits_per_pam, hard_out=hard_out, device=device
            )

        pam_pts = (
            Constellation("pam", self._num_bits_per_pam, dtype=torch.complex128, device=device)().real
            / math.sqrt(2.0)
        )
        self.register_buffer("_points", pam_pts.to(_real_dtype(dtype)), persistent=False)
        # Match Sionna's `self._points.var().item()` (unbiased sample variance of PAM points).
        self._es = float(pam_pts.var().item())

    def _ep_loop_torch(self, h_t_h: Tensor, h_t_y: Tensor, prec: float) -> Tensor:
        """Readable PyTorch reference for the `l` EP iterations on `[B, N, N]` `h_t_h`
        and `[B, N]` `h_t_y`. Returns PAM logits `[B, N, P]`."""
        rdtype = h_t_h.dtype
        device = h_t_h.device
        points = self._points.to(dtype=rdtype, device=device)
        batch_dims = h_t_y.shape[:-1]
        n = h_t_y.shape[-1]

        gam = torch.zeros(*batch_dims, n, dtype=rdtype, device=device)
        lam = torch.full((*batch_dims, n), 1.0 / self._es, dtype=rdtype, device=device)
        no = 0.5
        h_t_y_col = h_t_y.unsqueeze(-1)

        logits = None
        for _ in range(self._l):
            sigma_mat, _ = torch.linalg.inv_ex(
                h_t_h + no * torch.diag_embed(lam), check_errors=False
            )
            mu = (sigma_mat @ (h_t_y_col + no * gam.unsqueeze(-1))).squeeze(-1)
            sigma = torch.diagonal(sigma_mat * no, dim1=-2, dim2=-1)

            v_obs = torch.clamp(1.0 / (1.0 / sigma - lam), min=prec)
            x_obs = v_obs * (mu / sigma - gam)

            logits = -((x_obs.unsqueeze(-1) - points) ** 2) / (2.0 * v_obs.unsqueeze(-1))
            pmf = torch.softmax(logits, dim=-1)
            x = (points * pmf).sum(dim=-1, keepdim=True)
            v = ((points - x) ** 2 * pmf).sum(dim=-1).clamp(min=prec)
            x = x.squeeze(-1)

            lam_prop = 1.0 / v - 1.0 / v_obs
            gam_prop = x / v - x_obs / v_obs
            lam_new = torch.where(lam_prop < 0, lam, lam_prop)
            gam_new = torch.where(lam_prop < 0, gam, gam_prop)
            lam = (1.0 - self._beta) * lam_new + self._beta * lam
            gam = (1.0 - self._beta) * gam_new + self._beta * gam

        return logits

    def _ep_loop(self, h_t_h: Tensor, h_t_y: Tensor, prec: float) -> Tensor:
        points = self._points.to(dtype=h_t_y.dtype, device=h_t_y.device)
        if not _needs_grad(h_t_h, h_t_y, points) and _mimo_ops.runs(h_t_y):
            return _mimo_ops.ep_loop(
                h_t_h, h_t_y, points, self._l, self._beta, self._es, prec
            )
        return self._ep_loop_torch(h_t_h, h_t_y, prec)

    def forward(self, y: Tensor, h: Tensor, s: Tensor) -> Tensor:
        batch_shape = list(y.shape[:-1])
        if len(batch_shape) == 0:
            y, h, s = y.unsqueeze(0), h.unsqueeze(0), s.unsqueeze(0)
        elif len(batch_shape) > 1:
            n_b = math.prod(batch_shape)
            y = y.reshape(n_b, *y.shape[-1:])
            h = h.reshape(n_b, *h.shape[-2:])
            s = s.reshape(n_b, *s.shape[-2:])

        n_t = h.shape[-1]
        yw, hw, sw = whiten_channel(y, h, s, return_s=True)
        yr, hr, _ = complex2real_channel(yw, hw, sw)

        prec = 1e-12 if yr.dtype == torch.float64 else 1e-6
        h_t_h = hr.mT @ hr
        h_t_y = (hr.mT @ yr.unsqueeze(-1)).squeeze(-1)

        logits = self._ep_loop(h_t_h, h_t_y, prec)
        pam1 = logits[..., :n_t, :]
        pam2 = logits[..., n_t:, :]

        if self._output == "symbol" and self._hard_out:
            out = self._pam2qam(pam1.argmax(dim=-1).to(torch.int32), pam2.argmax(dim=-1).to(torch.int32))
        elif self._output == "symbol":
            out = self._pam2qam(pam1, pam2)
        else:
            llr1 = self._symbollogits2llrs(pam1)
            llr2 = self._symbollogits2llrs(pam2)
            out = torch.stack([llr1, llr2], dim=-1).flatten(-2)

        if len(batch_shape) == 0:
            return out.squeeze(0)
        if len(batch_shape) > 1:
            return out.reshape(*batch_shape, *out.shape[1:])
        return out


class MMSEPICDetector(nn.Module):
    """Minimum Mean Square Error with Parallel Interference Cancellation (MMSE-PIC)."""

    def __init__(
        self,
        output: str,
        demapping_method: str = "maxlog",
        num_iter: int = 1,
        constellation_type: str | None = None,
        num_bits_per_symbol: int | None = None,
        constellation: Constellation | None = None,
        hard_out: bool = False,
        dtype: torch.dtype = torch.complex64,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(num_iter, int) or num_iter < 1:
            raise ValueError("num_iter must be a positive integer")
        if output not in ("bit", "symbol"):
            raise ValueError("output must be one of: 'bit', 'symbol'")
        if demapping_method not in ("app", "maxlog"):
            raise ValueError("demapping_method must be one of: 'app', 'maxlog'")

        self._num_iter = num_iter
        self._output = output
        self._epsilon = 1e-4
        self._demapping_method = demapping_method
        self._hard_out = hard_out

        self._constellation = check_or_create(
            constellation_type, num_bits_per_symbol, constellation, dtype, device
        )
        k = self._constellation.num_bits_per_symbol
        self._llr2logits = LLRs2SymbolLogits(k, hard_out=False, device=device)
        if output == "symbol":
            self._llr2logits_out = LLRs2SymbolLogits(k, hard_out=hard_out, device=device)
            self._logits2llr = SymbolLogits2LLRs(demapping_method, k, device=device)
        c_dtype = self._constellation().dtype
        self._logits2moments = SymbolLogits2Moments(
            constellation=self._constellation, dtype=c_dtype, device=device
        )
        self._bit_demapper = Demapper(
            demapping_method,
            constellation=self._constellation,
            dtype=c_dtype,
            device=device,
        )

    def _mmse_pic_loop_torch(
        self,
        y_mf: Tensor,
        g: Tensor,
        gr: Tensor,
        llr_a_init: Tensor,
    ) -> Tensor:
        """Readable PyTorch reference for `num_iter` MMSE-PIC self-iterations.
        Returns extrinsic bit LLRs `llr_e` with shape `[..., S, K]`."""
        rdtype = gr.dtype
        llr_shape = llr_a_init.shape
        eye = torch.eye(gr.shape[-1], dtype=rdtype, device=gr.device)

        llr_d = llr_a_init
        llr_a = torch.zeros_like(llr_a_init)

        for _ in range(self._num_iter):
            llr_a = llr_d
            x_logits = self._llr2logits(llr_a)
            x_hat, var_x = self._logits2moments(x_logits)

            # Parallel interference cancellation
            y_mf_pic = (
                y_mf.unsqueeze(-1)
                + g * x_hat.unsqueeze(-2)
                - g @ x_hat.unsqueeze(-1)
            )

            var_x_r = torch.cat([var_x, var_x], dim=-1).real.to(rdtype)
            a = gr * var_x_r.unsqueeze(-2) + eye
            a_inv, _ = torch.linalg.inv_ex(a, check_errors=False)

            mu = (a_inv * gr.mT).sum(dim=-1)

            y_mf_pic_t = complex2real_vector(y_mf_pic.mT)
            y_mf_pic_t = torch.cat([y_mf_pic_t, y_mf_pic_t], dim=-2)

            x_hat_new = real2complex_vector((a_inv * y_mf_pic_t).sum(dim=-1) / mu)
            var_eff = mu / torch.clamp(1.0 - var_x_r * mu, min=self._epsilon)
            var_eff, _ = var_eff.chunk(2, dim=-1)
            no_eff = 1.0 / var_eff

            llr_d = self._bit_demapper(x_hat_new, no_eff, llr_a).reshape(llr_shape)

        return llr_d - llr_a

    def _mmse_pic_loop(
        self,
        y_mf: Tensor,
        g: Tensor,
        gr: Tensor,
        llr_a_init: Tensor,
    ) -> Tensor:
        points = self._constellation().to(dtype=y_mf.dtype, device=y_mf.device)
        if not _needs_grad(y_mf, g, gr, llr_a_init, points) and _mimo_ops.runs(y_mf):
            return _mimo_ops.mmse_pic_loop(
                y_mf,
                g,
                gr,
                llr_a_init,
                points,
                self._num_iter,
                self._demapping_method == "maxlog",
                self._epsilon,
            )
        return self._mmse_pic_loop_torch(y_mf, g, gr, llr_a_init)

    def forward(self, y: Tensor, h: Tensor, s: Tensor, prior: Tensor) -> Tensor:
        yw, hw = whiten_channel(y, h, s, return_s=False)
        y_mf = (hw.mH @ yw.unsqueeze(-1)).squeeze(-1)
        g = hw.mH @ hw
        hr = complex2real_matrix(hw)
        gr = hr.mT @ hr

        if self._output == "symbol" and prior.shape[-1] == self._constellation.num_points:
            llr_a = self._logits2llr(prior)
        else:
            llr_a = prior

        llr_e = self._mmse_pic_loop(y_mf, g, gr, llr_a)

        if self._output == "symbol":
            return self._llr2logits_out(llr_e)
        if self._hard_out:
            return (llr_e > 0).to(llr_e.dtype)
        return llr_e
