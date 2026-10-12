"""Successive Cancellation List (Fast-SCL) Polar decoder.

Follows `PolarSCLDecoder` in Sionna 2.2.1's `sionna/phy/fec/polar/decoding.py`
(Stimming et al. LLR-based SCL with Hashemi et al. Fast-SCL shortcuts: R0,
REP, and single-flip R1).

A depth-first traversal of the Polar tree is compiled once in `__init__` into
a flat instruction tape with precomputed workspace offsets:
- `llr[B, 2L, n - 1]`: intermediate stage LLRs (`stage s` at offset `2^s - 1`);
- `uhat[B, 2L, 2n - 4]`: intermediate re-encoded bits for stages `1..n_stages-1`;
- `bits[B, 2L, n]`: stage-0 leaf bit decisions.

On CPU the Rust engine (`src/phy/fec/polar/scl.rs`) decodes instead, in double
precision; it keeps `L` paths rather than `2L` and returns them best first. The
tape is the GPU path, until the engine has kernels.
"""

import enum
from typing import NamedTuple

import numpy as np
import torch
from torch import Tensor, nn
from torch.nn.functional import softplus

from sionna_rs._ops.phy.fec import polar as engine
from sionna_rs.phy.fec.crc import CRCDecoder, CRCEncoder
from sionna_rs.phy.fec.polar.encoding import polar_transform
from sionna_rs.phy.fec.polar.utils import is_pow2


class _Op(enum.IntEnum):
    F = 0
    G = 1
    COMBINE = 2
    LEAF_FROZEN = 3
    LEAF_INFO = 4
    R0 = 5
    REP = 6
    R1 = 7


class _TapeEntry(NamedTuple):
    op: int
    stage: int
    off: int
    length: int
    slot_a: int = 0
    slot_b: int = 0
    slot_c: int = 0


def _build_tape(frozen: np.ndarray, n: int) -> tuple[tuple[_TapeEntry, ...], int, int]:
    """Compiles the Polar tree into a flat Fast-SCL tape and returns
    `(tape, llr_size, uhat_size)`."""
    n_stages = n.bit_length() - 1
    slot_llr = [(1 << s) - 1 for s in range(n_stages)] + [-1]
    slot_uhat = [0] + [(1 << (s + 1)) - 4 for s in range(1, n_stages + 1)]
    llr_size = max((1 << n_stages) - 1, 1)
    uhat_size = max((1 << (n_stages + 1)) - 4, 1)
    tape: list[_TapeEntry] = []

    def u_dst(stage: int, off: int) -> int:
        return 0 if stage >= n_stages else slot_uhat[stage] + (off & ((1 << (stage + 1)) - 1))

    def visit(stage: int, off: int, length: int) -> None:
        if length == 1:
            op = _Op.LEAF_FROZEN if frozen[off] else _Op.LEAF_INFO
            tape.append(_TapeEntry(op, 0, off, 1, slot_llr[0]))
            return
        sub = frozen[off:off + length]
        n_frozen = int(sub.sum())
        if n_frozen == length:
            tape.append(_TapeEntry(_Op.R0, stage, off, length, slot_llr[stage], u_dst(stage, off)))
            return
        if n_frozen == 0:
            tape.append(_TapeEntry(_Op.R1, stage, off, length, slot_llr[stage], u_dst(stage, off)))
            return
        if n_frozen == length - 1 and sub[-1] == 0:
            tape.append(_TapeEntry(_Op.REP, stage, off, length, slot_llr[stage], u_dst(stage, off)))
            return

        half = length // 2
        tape.append(_TapeEntry(_Op.F, stage, off, length, slot_llr[stage], slot_llr[stage - 1]))
        visit(stage - 1, off, half)
        u_left = slot_uhat[stage - 1] + (off & (length - 1))
        tape.append(_TapeEntry(_Op.G, stage, off, length, slot_llr[stage], slot_llr[stage - 1], u_left))
        visit(stage - 1, off + half, half)
        if stage < n_stages:
            tape.append(_TapeEntry(_Op.COMBINE, stage, off, length, u_left, u_dst(stage, off)))

    visit(n_stages, 0, n)
    return tuple(tape), llr_size, uhat_size


class PolarSCLDecoder(nn.Module):
    """Fast Successive Cancellation List (SCL) decoder, with optional CRC aid.

    :param frozen_pos: 1-D integer indices of the `n - k` frozen bits.
    :param n: codeword length (power of 2, `>= 2`).
    :param list_size: number of surviving paths `L` (power of 2).
    :param crc_degree: optional 5G CRC polynomial for list selection.
    :param ind_iil_inv: optional inverse input-bit interleaver indices `[k]`
        applied before CRC checking (used by 5G downlink).
    :param return_crc_status: if True, return `(u_hat, crc_status)`.

    Input: `llr_ch`, `[..., n]` logits `ln(Pr(1)/Pr(0))`.
    Output: `u_hat` `[..., k]` (or `(u_hat, crc_status)` with `[...]` bool).
    """

    LLR_MAX = 30.0

    def __init__(self, frozen_pos: np.ndarray, n: int, list_size: int = 8,
                 crc_degree: str | None = None, ind_iil_inv: np.ndarray | None = None,
                 return_crc_status: bool = False, device: torch.device | str | None = None):
        super().__init__()
        n, list_size = int(n), int(list_size)
        frozen = np.asarray(frozen_pos, dtype=np.int64)
        if not is_pow2(n) or n < 2 or len(frozen) > n:
            raise ValueError(f"invalid polar parameters len(frozen_pos)={len(frozen)}, n={n}")
        if not is_pow2(list_size):
            raise ValueError(f"list_size must be a power of 2, got {list_size}")
        if return_crc_status and crc_degree is None:
            raise ValueError("return_crc_status requires crc_degree")

        self.n, self.list_size = n, list_size
        self.frozen_pos = frozen
        self.info_pos = np.setdiff1d(np.arange(n, dtype=np.int64), frozen)
        self.k = len(self.info_pos)
        self.llr_max = self.LLR_MAX
        self.return_crc_status = return_crc_status
        self._n_stages = n.bit_length() - 1

        frozen_ind = np.zeros(n, dtype=np.int8)
        frozen_ind[frozen] = 1
        self._tape, self._llr_size, self._uhat_size = _build_tape(frozen_ind, n)
        self.register_buffer("_frozen_mask", engine.frozen_mask(frozen, n).to(device))
        # Flat `[tape_len, 8]` int32 tape padded to a multiple of 16 rows with -1 (NOP) for GPU.
        padded_len = -(-max(len(self._tape), 1) // 16) * 16
        tape_rows = [[int(e.op), e.stage, e.off, e.length, e.slot_a, e.slot_b, e.slot_c, 0]
                     for e in self._tape]
        tape_rows.extend([[-1, 0, 0, 0, 0, 0, 0, 0]] * (padded_len - len(tape_rows)))
        self.register_buffer("_tape_t", torch.tensor(tape_rows, dtype=torch.int32, device=device))

        self.register_buffer("_info_pos", torch.tensor(self.info_pos, dtype=torch.int64, device=device))
        pm_init = torch.full((2 * list_size,), float("inf"), dtype=torch.float64, device=device)
        pm_init[0] = 0.0
        pm_init[list_size] = 0.0
        self.register_buffer("_pm_init", pm_init)

        if crc_degree is not None:
            self._crc_encoder = CRCEncoder(crc_degree, device=device)
            self._crc_decoder = CRCDecoder(self._crc_encoder)
            self.k_crc = self._crc_encoder.crc_length
            if self.k < self.k_crc:
                raise ValueError(f"k={self.k} is smaller than CRC length {self.k_crc}")
        else:
            self._crc_decoder = None
            self.k_crc = 0

        if ind_iil_inv is not None:
            if len(ind_iil_inv) != self.k:
                raise ValueError(f"ind_iil_inv must have length k={self.k}")
            self.register_buffer("_ind_iil_inv", torch.tensor(ind_iil_inv, dtype=torch.int64, device=device))
        else:
            self._ind_iil_inv = None

    def _cn(self, x: Tensor, y: Tensor) -> Tensor:
        xc = x.clamp(-self.llr_max, self.llr_max)
        yc = y.clamp(-self.llr_max, self.llr_max)
        return (torch.sign(xc) * torch.sign(yc) * torch.minimum(xc.abs(), yc.abs())
                + softplus(-(xc + yc).abs()) - softplus(-(xc - yc).abs()))

    def _topk_tile(self, pm: Tensor, llr: Tensor, uhat: Tensor, bits: Tensor):
        b, L = pm.shape[0], self.list_size
        _, top = torch.topk(-pm, L, dim=-1)
        idx = top.repeat(1, 2)
        idx3 = idx.view(b, 2 * L, 1)
        return (
            torch.gather(pm, 1, idx),
            torch.gather(llr, 1, idx3.expand(-1, -1, llr.shape[2])),
            torch.gather(uhat, 1, idx3.expand(-1, -1, uhat.shape[2])),
            torch.gather(bits, 1, idx3.expand(-1, -1, bits.shape[2])),
        )

    def _decode(self, llr_ch: Tensor) -> tuple[Tensor, Tensor]:
        b, L, n, n_stages = llr_ch.shape[0], self.list_size, self.n, self._n_stages
        dev, dt = llr_ch.device, llr_ch.dtype

        llr = torch.zeros(b, 2 * L, self._llr_size, dtype=dt, device=dev)
        uhat = torch.zeros(b, 2 * L, self._uhat_size, dtype=torch.int8, device=dev)
        bits = torch.zeros(b, 2 * L, n, dtype=torch.int8, device=dev)
        pm = self._pm_init.to(dtype=dt, device=dev).expand(b, -1).clone()

        for e in self._tape:
            op, stage, off, length = e.op, e.stage, e.off, e.length
            half = length // 2

            if op == _Op.F:
                if stage == n_stages:
                    x, y = llr_ch[:, off:off + half].unsqueeze(1), llr_ch[:, off + half:off + length].unsqueeze(1)
                else:
                    x, y = llr[:, :, e.slot_a:e.slot_a + half], llr[:, :, e.slot_a + half:e.slot_a + length]
                llr[:, :, e.slot_b:e.slot_b + half] = self._cn(x, y)

            elif op == _Op.G:
                if stage == n_stages:
                    x, y = llr_ch[:, off:off + half].unsqueeze(1), llr_ch[:, off + half:off + length].unsqueeze(1)
                else:
                    x, y = llr[:, :, e.slot_a:e.slot_a + half], llr[:, :, e.slot_a + half:e.slot_a + length]
                u = (bits[:, :, off:off + half] if stage == 1 else uhat[:, :, e.slot_c:e.slot_c + half]).to(dt)
                llr[:, :, e.slot_b:e.slot_b + half] = (1.0 - 2.0 * u) * x + y

            elif op == _Op.COMBINE:
                if stage == 1:
                    ul, ur = bits[:, :, off:off + half], bits[:, :, off + half:off + length]
                else:
                    ul, ur = uhat[:, :, e.slot_a:e.slot_a + half], uhat[:, :, e.slot_a + half:e.slot_a + length]
                uhat[:, :, e.slot_b:e.slot_b + half] = ul ^ ur
                uhat[:, :, e.slot_b + half:e.slot_b + length] = ur

            elif op == _Op.LEAF_FROZEN:
                pm.add_(softplus(-llr[:, :, e.slot_a]))

            elif op == _Op.LEAF_INFO:
                bits[:, L:, off] = 1
                u = bits[:, :, off].to(dt)
                pm.add_(softplus(-(1.0 - 2.0 * u) * llr[:, :, e.slot_a]))
                pm, llr, uhat, bits = self._topk_tile(pm, llr, uhat, bits)

            elif op == _Op.R0:
                lv = llr_ch[:, off:off + length].unsqueeze(1) if stage == n_stages else llr[:, :, e.slot_a:e.slot_a + length]
                pm.add_(softplus(-lv).sum(dim=-1))
                if stage < n_stages:
                    uhat[:, :, e.slot_b:e.slot_b + length] = 0

            elif op == _Op.REP:
                lv = (llr_ch[:, off:off + length].unsqueeze(1).expand(b, 2 * L, length)
                      if stage == n_stages else llr[:, :, e.slot_a:e.slot_a + length])
                llr_pm = torch.cat([lv[:, :L, :], -lv[:, L:, :]], dim=1)
                pm.add_(softplus(-llr_pm).sum(dim=-1))
                if stage < n_stages:
                    uhat[:, :L, e.slot_b:e.slot_b + length] = 0
                    uhat[:, L:, e.slot_b:e.slot_b + length] = 1
                bits[:, L:, off + length - 1] = 1
                pm, llr, uhat, bits = self._topk_tile(pm, llr, uhat, bits)

            elif op == _Op.R1:
                lv = (llr_ch[:, off:off + length].unsqueeze(1).expand(b, 2 * L, length)
                      if stage == n_stages else llr[:, :, e.slot_a:e.slot_a + length])
                abs_l = lv.abs()
                pm_add = softplus(-abs_l).sum(dim=-1)
                delta, j = abs_l.min(dim=-1)
                c_hat = (lv < 0).to(torch.int8)
                flip = torch.zeros_like(c_hat)
                flip[:, L:].scatter_(2, j[:, L:].unsqueeze(-1), 1)
                c_hat = c_hat ^ flip
                pm_add[:, L:] = pm_add[:, L:] + delta[:, L:]
                pm.add_(pm_add)
                if stage < n_stages:
                    uhat[:, :, e.slot_b:e.slot_b + length] = c_hat
                polar_transform(c_hat)
                bits[:, :, off:off + length] = c_hat
                pm, llr, uhat, bits = self._topk_tile(pm, llr, uhat, bits)

        ind = torch.argsort(pm, dim=-1)
        pm = torch.gather(pm, 1, ind)
        bits = torch.gather(bits, 1, ind.view(b, 2 * L, 1).expand(-1, -1, n))
        return bits, pm

    def forward(self, llr_ch: Tensor) -> Tensor | tuple[Tensor, Tensor]:
        if llr_ch.shape[-1] != self.n:
            raise ValueError(f"last dimension must be n={self.n}, got {llr_ch.shape[-1]}")
        shape = llr_ch.shape
        x = llr_ch.reshape(-1, self.n)
        llr = (-x).clamp(-self.llr_max, self.llr_max)
        use_engine = engine.runs(x) and (
            x.device.type == "cpu" or self.list_size <= engine.MAX_CUDA_LIST_SIZE
        )
        if use_engine:  # hard decisions: no gradient to keep
            bits, pm = engine.decode_scl(x.detach(), self._frozen_mask.to(x.device),
                                         self.list_size, self.llr_max,
                                         tape=self._tape_t.to(x.device))
        else:
            bits, pm = self._decode(llr)
        info_pos = self._info_pos.to(llr.device)

        crc_valid = None
        if self._crc_decoder is not None:
            u_list = bits[:, :, info_pos].to(llr.dtype)
            if self._ind_iil_inv is not None:
                u_list = u_list[:, :, self._ind_iil_inv.to(llr.device)]
            _, crc_valid = self._crc_decoder(u_list)
            pm = pm + (1.0 - crc_valid.to(llr.dtype)).squeeze(-1) * (self.llr_max * self.k)

        cand = torch.argmin(pm, dim=-1)
        rows = torch.arange(bits.shape[0], device=bits.device)
        u_hat = bits[rows, cand][:, info_pos].to(llr.dtype).reshape(*shape[:-1], self.k)
        if self.return_crc_status:
            status = crc_valid[rows, cand].squeeze(-1).reshape(*shape[:-1])
            return u_hat, status
        return u_hat
