"""Polar decoders: Successive Cancellation (SC), Belief Propagation (BP), and
the 5G NR rate-recovery wrapper (`Polar5GDecoder`).

Follows `PolarSCDecoder`, `PolarBPDecoder`, and `Polar5GDecoder` in Sionna
2.2.1's `sionna/phy/fec/polar/decoding.py`; `PolarSCLDecoder` lives in `scl.py`
and is re-exported here.

Two paths decode the same way:
- the Rust engine (`sionna_rs._ops.phy.fec.polar`), on CPU, without gradients;
  the maths is in `src/phy/fec/polar/`. It computes in double precision
  whatever the input's;
- plain PyTorch, Sionna's formulation, differentiable by autograd where Sionna
  is (BP with soft outputs): on a GPU, and for gradients.

Inputs are channel logits `ln(Pr(1) / Pr(0))` (flipped internally to LLRs
`ln(Pr(0) / Pr(1))`, matching Sionna and the rest of sionna-rs).
"""

import warnings

import numpy as np
import torch
from torch import Tensor, nn

from sionna_rs._ops.phy.fec import polar as engine
from sionna_rs.phy.fec.crc import CRCDecoder
from sionna_rs.phy.fec.polar.encoding import (
    Polar5GEncoder,
    channel_interleave_indices,
    input_interleave_indices,
    subblock_interleave_indices,
)
from sionna_rs.phy.fec.polar.scl import PolarSCLDecoder
from sionna_rs.phy.fec.polar.utils import is_pow2

__all__ = ["PolarSCDecoder", "PolarSCLDecoder", "PolarBPDecoder", "Polar5GDecoder"]


def _boxplus(x: Tensor, y: Tensor, llr_max: float) -> Tensor:
    """Exact boxplus on clamped LLRs: `ln((1 + e^(x+y)) / (e^x + e^y))`."""
    xc = x.clamp(-llr_max, llr_max)
    yc = y.clamp(-llr_max, llr_max)
    return torch.log(1.0 + torch.exp(xc + yc)) - torch.log(torch.exp(xc) + torch.exp(yc))


class PolarSCDecoder(nn.Module):
    """Successive Cancellation (SC) Polar decoder.

    :param frozen_pos: 1-D integer indices of the `n - k` frozen bits.
    :param n: codeword length (power of 2).

    Input: `llr_ch`, `[..., n]` logits. Output: `[..., k]` hard bits.
    """

    LLR_MAX = 30.0

    def __init__(self, frozen_pos: np.ndarray, n: int, device: torch.device | str | None = None):
        super().__init__()
        n = int(n)
        frozen = np.asarray(frozen_pos, dtype=np.int64)
        if not is_pow2(n) or len(frozen) > n:
            raise ValueError(f"invalid polar parameters len(frozen_pos)={len(frozen)}, n={n}")
        self.n = n
        self.frozen_pos = frozen
        self.info_pos = np.setdiff1d(np.arange(n, dtype=np.int64), frozen)
        self.k = len(self.info_pos)
        self.llr_max = self.LLR_MAX
        frozen_ind = np.zeros(n, dtype=bool)
        frozen_ind[frozen] = True
        self._frozen_ind = frozen_ind
        self.register_buffer("_frozen_mask", engine.frozen_mask(frozen, n).to(device))
        self.register_buffer("_info_pos", torch.tensor(self.info_pos, dtype=torch.int64, device=device))

    def _sc(self, llr: Tensor, off: int, length: int) -> tuple[Tensor, Tensor]:
        if length == 1:
            if self._frozen_ind[off]:
                z = torch.zeros_like(llr)
                return z, z
            u = (llr <= 0.0).to(llr.dtype)
            return u, u
        half = length // 2
        l1, l2 = llr[..., :half], llr[..., half:]
        u1, u1_up = self._sc(_boxplus(l1, l2, self.llr_max), off, half)
        u2, u2_up = self._sc((1.0 - 2.0 * u1_up) * l1 + l2, off + half, half)
        u_hat = torch.cat([u1, u2], dim=-1)
        u1_xor = (u1_up.to(torch.int8) ^ u2_up.to(torch.int8)).to(llr.dtype)
        return u_hat, torch.cat([u1_xor, u2_up], dim=-1)

    def forward(self, llr_ch: Tensor) -> Tensor:
        if llr_ch.shape[-1] != self.n:
            raise ValueError(f"last dimension must be n={self.n}, got {llr_ch.shape[-1]}")
        x = llr_ch.reshape(-1, self.n)
        if engine.runs(x):  # hard decisions: no gradient to keep
            u_n = engine.decode_sc(x.detach(), self._frozen_mask.to(x.device), self.llr_max)
        else:
            u_n, _ = self._sc(-x, 0, self.n)
        return u_n[:, self._info_pos.to(x.device)].reshape(*llr_ch.shape[:-1], self.k)


class PolarBPDecoder(nn.Module):
    """Iterative Belief Propagation (BP) Polar decoder over the factor graph.

    Differentiable when `hard_out=False`.

    :param frozen_pos: 1-D integer indices of the `n - k` frozen bits.
    :param n: codeword length (power of 2).
    :param num_iter: number of forward/backward sweeps (`>= 1`).
    :param hard_out: return hard bits (0/1) if True, else soft logits.

    Input: `llr_ch`, `[..., n]` logits. Output: `[..., k]` bits or logits.
    """

    LLR_MAX = 19.3

    def __init__(self, frozen_pos: np.ndarray, n: int, num_iter: int = 20,
                 hard_out: bool = True, device: torch.device | str | None = None):
        super().__init__()
        n = int(n)
        frozen = np.asarray(frozen_pos, dtype=np.int64)
        if not is_pow2(n) or len(frozen) > n:
            raise ValueError(f"invalid polar parameters len(frozen_pos)={len(frozen)}, n={n}")
        if num_iter <= 0:
            raise ValueError(f"num_iter must be positive, got {num_iter}")

        self.n = n
        self.frozen_pos = frozen
        self.info_pos = np.setdiff1d(np.arange(n, dtype=np.int64), frozen)
        self.k = len(self.info_pos)
        self.num_iter = int(num_iter)
        self.hard_out = hard_out
        self.llr_max = self.LLR_MAX
        self._n_stages = n.bit_length() - 1
        self.register_buffer("_frozen_mask", engine.frozen_mask(frozen, n).to(device))

        self.register_buffer("_info_pos", torch.tensor(self.info_pos, dtype=torch.int64, device=device))
        self.register_buffer("_frozen_pos", torch.tensor(frozen, dtype=torch.int64, device=device))

        # Per-stage butterfly index tables.
        idx = np.arange(n // 2, dtype=np.int64)
        ind1, ind2, inv = [], [], []
        for s in range(self._n_stages):
            i1 = idx * 2 - (idx % (1 << s))
            i2 = i1 + (1 << s)
            ind1.append(i1)
            ind2.append(i2)
            inv.append(np.argsort(np.concatenate([i1, i2])))
        self.register_buffer("_ind1", torch.tensor(np.stack(ind1), dtype=torch.int64, device=device))
        self.register_buffer("_ind2", torch.tensor(np.stack(ind2), dtype=torch.int64, device=device))
        self.register_buffer("_inv", torch.tensor(np.stack(inv), dtype=torch.int64, device=device))

    def forward(self, llr_ch: Tensor) -> Tensor:
        if llr_ch.shape[-1] != self.n:
            raise ValueError(f"last dimension must be n={self.n}, got {llr_ch.shape[-1]}")
        x = llr_ch.reshape(-1, self.n)
        needs_grad = not self.hard_out and torch.is_grad_enabled() and x.requires_grad
        if engine.runs(x) and not needs_grad:
            u_llr = engine.decode_bp(x.detach(), self._frozen_mask.to(x.device), self.num_iter,
                                     self.llr_max)[:, self._info_pos.to(x.device)]
            out = (u_llr >= 0).to(x.dtype) if self.hard_out else u_llr
            return out.reshape(*llr_ch.shape[:-1], self.k)

        llr = -x
        b, dev, dt = llr.shape[0], llr.device, llr.dtype

        msg_r_in = torch.zeros((b, self.n), dtype=dt, device=dev)
        msg_r_in[:, self._frozen_pos.to(dev)] = self.llr_max
        zeros_half = torch.zeros((b, self.n // 2), dtype=dt, device=dev)
        ind1, ind2, inv = self._ind1.to(dev), self._ind2.to(dev), self._inv.to(dev)

        msg_l_prev: list[Tensor | None] | None = None
        for it in range(self.num_iter):
            msg_r: list[Tensor | None] = [None] * (self._n_stages + 1)
            msg_l: list[Tensor | None] = [None] * (self._n_stages + 1)
            # Left-to-right sweep.
            for s in range(self._n_stages):
                i1, i2 = ind1[s], ind2[s]
                if s == self._n_stages - 1:
                    l1, l2 = llr[:, i1], llr[:, i2]
                elif it == 0:
                    l1, l2 = zeros_half, zeros_half
                else:
                    src_l = msg_l_prev[s + 1]
                    l1, l2 = src_l[:, i1], src_l[:, i2]
                src_r = msg_r_in if s == 0 else msg_r[s]
                r1, r2 = src_r[:, i1], src_r[:, i2]
                r1_out = _boxplus(r1, l2 + r2, self.llr_max)
                r2_out = _boxplus(r1, l1, self.llr_max) + r2
                msg_r[s + 1] = torch.cat([r1_out, r2_out], dim=1)[:, inv[s]]

            # Right-to-left sweep.
            for s in range(self._n_stages - 1, -1, -1):
                i1, i2 = ind1[s], ind2[s]
                src_l = llr if s == self._n_stages - 1 else msg_l[s + 1]
                l1, l2 = src_l[:, i1], src_l[:, i2]
                src_r = msg_r_in if s == 0 else msg_r[s]
                r1, r2 = src_r[:, i1], src_r[:, i2]
                l1_out = _boxplus(l1, l2 + r2, self.llr_max)
                l2_out = _boxplus(r1, l1, self.llr_max) + l2
                msg_l[s] = torch.cat([l1_out, l2_out], dim=1)[:, inv[s]]

            msg_l_prev = msg_l

        u_hat = msg_l_prev[0][:, self._info_pos.to(dev)]
        out = (u_hat <= 0.0).to(dt) if self.hard_out else -u_hat
        return out.reshape(*llr_ch.shape[:-1], self.k)


class Polar5GDecoder(nn.Module):
    """5G NR Polar decoder with rate recovery and CRC check.

    Wraps `PolarSCDecoder`, `PolarSCLDecoder`, or `PolarBPDecoder` with the
    inverse channel/sub-block/input interleavers and de-rate-matching of
    3GPP TS 38.212 section 5.4.1.

    Input: `llr_ch`, `[..., n]` logits.
    Output: `[..., k]` bits (or `(bits, crc_status)` when `return_crc_status=True`).
    """

    LLR_MAX = 100.0

    def __init__(self, enc_polar: Polar5GEncoder, dec_type: str = "SC",
                 list_size: int = 8, num_iter: int = 20, return_crc_status: bool = False,
                 device: torch.device | str | None = None):
        super().__init__()
        if not isinstance(enc_polar, Polar5GEncoder):
            raise TypeError("enc_polar must be a Polar5GEncoder")
        self.enc_polar = enc_polar
        self.dec_type = dec_type
        self.k_target, self.n_target = enc_polar.k_target, enc_polar.n_target
        self.k_polar, self.n_polar = enc_polar.k_polar, enc_polar.n_polar
        self.k_crc = enc_polar.enc_crc.crc_length
        self.llr_max = self.LLR_MAX
        self.return_crc_status = return_crc_status
        self._bil = enc_polar.channel_type == "uplink"
        self._iil = enc_polar.channel_type == "downlink"

        ind_ch_inv = np.argsort(channel_interleave_indices(self.n_target))
        ind_sub_inv = np.argsort(subblock_interleave_indices(self.n_polar))
        ind_iil_inv = np.argsort(input_interleave_indices(self.k_polar)) if self._iil else None

        self.register_buffer("_ind_ch_inv", torch.tensor(ind_ch_inv, dtype=torch.int64, device=device))
        self.register_buffer("_ind_sub_inv", torch.tensor(ind_sub_inv, dtype=torch.int64, device=device))
        if ind_iil_inv is not None:
            self.register_buffer("_ind_iil_inv", torch.tensor(ind_iil_inv, dtype=torch.int64, device=device))
        else:
            self._ind_iil_inv = None

        if dec_type == "SC":
            warnings.warn(
                "5G Polar codes use an integrated CRC that SC decoding cannot use; "
                "consider dec_type='SCL'.",
                UserWarning,
                stacklevel=2,
            )
            self.polar_dec = PolarSCDecoder(enc_polar.frozen_pos, self.n_polar, device=device)
        elif dec_type == "SCL":
            self.polar_dec = PolarSCLDecoder(
                enc_polar.frozen_pos, self.n_polar, list_size=list_size,
                crc_degree=enc_polar.enc_crc.crc_degree, ind_iil_inv=ind_iil_inv,
                device=device,
            )
        elif dec_type == "BP":
            warnings.warn(
                "5G Polar codes use an integrated CRC that BP decoding cannot use; "
                "consider dec_type='SCL'.",
                UserWarning,
                stacklevel=2,
            )
            self.polar_dec = PolarBPDecoder(
                enc_polar.frozen_pos, self.n_polar, num_iter=num_iter,
                hard_out=True, device=device,
            )
        else:
            raise ValueError(f"unknown dec_type {dec_type!r}; expected 'SC', 'SCL', or 'BP'")

        self._dec_crc = (
            (self.polar_dec._crc_decoder if dec_type == "SCL" else CRCDecoder(enc_polar.enc_crc))
            if return_crc_status else None
        )

    def forward(self, llr_ch: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        if llr_ch.shape[-1] != self.n_target:
            raise ValueError(f"last dimension must be n={self.n_target}, got {llr_ch.shape[-1]}")
        shape = llr_ch.shape
        x = llr_ch.reshape(-1, self.n_target)
        dev, dt = x.device, x.dtype

        # 1. Undo channel interleaving (uplink).
        if self._bil:
            x = x[:, self._ind_ch_inv.to(dev)]

        # 2. Undo repetition, puncturing, or shortening.
        if self.n_target >= self.n_polar:
            dematched = torch.zeros((x.shape[0], self.n_polar), dtype=dt, device=dev)
            idx = (torch.arange(self.n_target, device=dev) % self.n_polar).unsqueeze(0).expand(x.shape[0], -1)
            dematched.scatter_add_(1, idx, x)
        elif self.k_polar / self.n_target <= 7 / 16:  # puncturing: unknown bits -> 0 logit
            pad = torch.zeros((x.shape[0], self.n_polar - self.n_target), dtype=dt, device=dev)
            dematched = torch.cat([pad, x], dim=1)
        else:  # shortening: known 0 bits -> -llr_max logit
            pad = torch.full((x.shape[0], self.n_polar - self.n_target), -self.llr_max, dtype=dt, device=dev)
            dematched = torch.cat([x, pad], dim=1)

        # 3. Undo sub-block interleaving and run the mother decoder.
        u_crc = self.polar_dec(dematched[:, self._ind_sub_inv.to(dev)])

        # 4. Undo input bit interleaving (downlink).
        if self._ind_iil_inv is not None:
            u_crc = u_crc[:, self._ind_iil_inv.to(dev)]

        # 5. Strip (and optionally verify) CRC.
        if self.return_crc_status:
            u_hat, status = self._dec_crc(u_crc)
            return u_hat.reshape(*shape[:-1], self.k_target), status.reshape(*shape[:-1])
        return u_crc[:, :-self.k_crc].reshape(*shape[:-1], self.k_target)
