"""MIMO detector custom operations: `ml_logits`, `kbest_search`, `ep_loop`, `mmse_pic_loop`.

Registered with `torch.library.custom_op` so they work with `torch.compile` and
CUDA graphs. PyTorch allocates outputs and work buffers; the Rust/CUDA engine
(`_native.phy.mimo`) writes into them on PyTorch's current stream.
"""

import torch
from torch import Tensor

from sionna_rs import _native
from sionna_rs._ops.launch import aligned, padded, raw

_mimo = _native.phy.mimo


def runs(x: Tensor) -> bool:
    """True when the Rust/CUDA engine can execute for tensor `x`."""
    if x.device.type == "cpu":
        return x.dtype in (torch.float32, torch.float64, torch.complex64, torch.complex128)
    return (
        x.device.type == "cuda"
        and _native.HAS_CUDA
        and x.dtype in (torch.float32, torch.complex64)
    )


@torch.library.custom_op("sionna_rs::ml_logits", mutates_args=())
def _ml_logits(
    y: Tensor,
    h: Tensor,
    points: Tensor,
    prior: Tensor | None,
    maxlog: bool,
) -> Tensor:
    batch, m, _ = y.shape
    s = h.shape[2]
    p = points.shape[0]
    if batch == 0:
        return y.new_empty(0, s, p)

    y_p = padded(aligned(y))
    h_p = padded(aligned(h))
    pts = aligned(points)
    pr_p = padded(aligned(prior)) if prior is not None else None
    rows = y_p.shape[0]

    out = y.new_empty(rows, s, p)
    work = y.new_empty(s * p * rows) if y.device.type == "cuda" else y.new_empty(0)
    _mimo.ml_logits(
        out.data_ptr(),
        y_p.data_ptr(),
        h_p.data_ptr(),
        pts.data_ptr(),
        0 if pr_p is None else pr_p.data_ptr(),
        work.data_ptr() if y.device.type == "cuda" else 0,
        rows,
        m,
        s,
        p,
        maxlog,
        *raw(y_p),
    )
    return out[:batch]


@_ml_logits.register_fake
def _(y, h, points, prior, maxlog):
    return y.new_empty(y.shape[0], h.shape[2], points.shape[0])


@torch.library.custom_op("sionna_rs::kbest_search", mutates_args=())
def _kbest_search(
    y: Tensor,
    r: Tensor,
    points: Tensor,
    k: int,
    is_complex: bool,
) -> tuple[Tensor, Tensor]:
    batch = y.shape[0]
    s = y.shape[1]
    p = points.shape[0]
    if batch == 0:
        return y.new_empty(0, k), torch.empty(0, k, s, dtype=torch.int32, device=y.device)

    y_p = padded(aligned(y))
    r_p = padded(aligned(r))
    pts = aligned(points)
    rows = y_p.shape[0]

    out_d = y.new_empty(rows, k)
    out_i = torch.empty(rows, k, s, dtype=torch.int32, device=y.device)
    if y.device.type == "cuda":
        work_f = y.new_empty((2 * k + k * p) * rows)
        work_i = torch.empty(2 * k * s * rows, dtype=torch.int32, device=y.device)
    else:
        work_f = y.new_empty(0)
        work_i = torch.empty(0, dtype=torch.int32, device=y.device)

    _mimo.kbest_search(
        out_d.data_ptr(),
        out_i.data_ptr(),
        y_p.data_ptr(),
        r_p.data_ptr(),
        pts.data_ptr(),
        work_f.data_ptr() if y.device.type == "cuda" else 0,
        work_i.data_ptr() if y.device.type == "cuda" else 0,
        rows,
        s,
        k,
        p,
        is_complex,
        *raw(y_p),
    )
    return out_d[:batch], out_i[:batch]


@_kbest_search.register_fake
def _(y, r, points, k, is_complex):
    return y.new_empty(y.shape[0], k), torch.empty(
        y.shape[0], k, y.shape[1], dtype=torch.int32, device=y.device
    )


@torch.library.custom_op("sionna_rs::ep_loop", mutates_args=())
def _ep_loop(
    h_t_h: Tensor,
    h_t_y: Tensor,
    points: Tensor,
    num_iter: int,
    beta: float,
    es: float,
    prec: float,
) -> Tensor:
    batch, n = h_t_y.shape
    p = points.shape[0]
    if batch == 0:
        return h_t_y.new_empty(0, n, p)

    hth_p = padded(aligned(h_t_h))
    hty_p = padded(aligned(h_t_y))
    pts = aligned(points)
    rows = hty_p.shape[0]

    out = h_t_y.new_empty(rows, n, p)
    work = (
        h_t_y.new_empty((2 * n * n + 3 * n + p) * rows)
        if h_t_y.device.type == "cuda"
        else h_t_y.new_empty(0)
    )
    _mimo.ep_loop(
        out.data_ptr(),
        hth_p.data_ptr(),
        hty_p.data_ptr(),
        pts.data_ptr(),
        work.data_ptr() if h_t_y.device.type == "cuda" else 0,
        rows,
        n,
        p,
        num_iter,
        beta,
        es,
        prec,
        *raw(hty_p),
    )
    return out[:batch]


@_ep_loop.register_fake
def _(h_t_h, h_t_y, points, num_iter, beta, es, prec):
    return h_t_y.new_empty(h_t_y.shape[0], h_t_y.shape[1], points.shape[0])


@torch.library.custom_op("sionna_rs::mmse_pic_loop", mutates_args=())
def _mmse_pic_loop(
    y_mf: Tensor,
    g: Tensor,
    gr: Tensor,
    llr_a_init: Tensor,
    points: Tensor,
    num_iter: int,
    maxlog: bool,
    epsilon: float,
) -> Tensor:
    batch, s, num_bits = llr_a_init.shape
    p = points.shape[0]
    if batch == 0:
        return llr_a_init.new_empty(0, s, num_bits)

    ymf_p = padded(aligned(y_mf))
    g_p = padded(aligned(g))
    gr_p = padded(aligned(gr))
    llr_p = padded(aligned(llr_a_init))
    pts = aligned(points)
    rows = llr_p.shape[0]

    n = 2 * s
    sk = s * num_bits
    out = llr_a_init.new_empty(rows, s, num_bits)
    work = (
        llr_a_init.new_empty((2 * sk + 4 * s + 2 * n + 4 * n * n + p) * rows)
        if llr_a_init.device.type == "cuda"
        else llr_a_init.new_empty(0)
    )
    _mimo.mmse_pic_loop(
        out.data_ptr(),
        ymf_p.data_ptr(),
        g_p.data_ptr(),
        gr_p.data_ptr(),
        llr_p.data_ptr(),
        pts.data_ptr(),
        work.data_ptr() if llr_a_init.device.type == "cuda" else 0,
        rows,
        s,
        num_bits,
        num_iter,
        maxlog,
        epsilon,
        *raw(llr_p),
    )
    return out[:batch]


@_mmse_pic_loop.register_fake
def _(y_mf, g, gr, llr_a_init, points, num_iter, maxlog, epsilon):
    return torch.empty_like(llr_a_init)


def ml_logits(
    y: Tensor,
    h: Tensor,
    points: Tensor,
    prior: Tensor | None,
    maxlog: bool,
) -> Tensor:
    """Computes `[..., S, P]` symbol logits from whitened complex `y` `[..., M]`,
    `h` `[..., M, S]`, `points` `[P]`, optional `prior` `[..., S, P]`."""
    batch_shape = y.shape[:-1]
    m, s = h.shape[-2], h.shape[-1]
    p = points.shape[0]
    n_b = y.numel() // m if m > 0 else 0
    y_r = torch.view_as_real(y.resolve_conj().reshape(n_b, m).contiguous())
    h_r = torch.view_as_real(h.resolve_conj().reshape(n_b, m, s).contiguous())
    pts_r = torch.view_as_real(points.resolve_conj().contiguous())
    pr_r = prior.reshape(n_b, s, p).to(y_r.dtype).contiguous() if prior is not None else None
    out = _ml_logits(y_r, h_r, pts_r, pr_r, maxlog)
    return out.reshape(*batch_shape, s, p)


def kbest_search(
    y: Tensor,
    r: Tensor,
    points: Tensor,
    k: int,
) -> tuple[Tensor, Tensor]:
    """Runs K-Best tree search on `[B, S]` `y` and `[B, S, S]` `r` (real or complex).
    Returns `(dists [B, K], path_inds [B, K, S] int32)`."""
    is_complex = y.is_complex()
    if is_complex:
        y_in = torch.view_as_real(y.resolve_conj().contiguous())
        r_in = torch.view_as_real(r.resolve_conj().contiguous())
        pts_in = torch.view_as_real(points.resolve_conj().contiguous())
    else:
        y_in = y.contiguous()
        r_in = r.contiguous()
        pts_in = points.contiguous()
    return _kbest_search(y_in, r_in, pts_in, k, is_complex)


def ep_loop(
    h_t_h: Tensor,
    h_t_y: Tensor,
    points: Tensor,
    num_iter: int,
    beta: float,
    es: float,
    prec: float,
) -> Tensor:
    """Runs `num_iter` EP iterations on `[B, N, N]` `h_t_h` and `[B, N]` `h_t_y`.
    Returns PAM logits `[B, N, P]`."""
    return _ep_loop(
        h_t_h.contiguous(),
        h_t_y.contiguous(),
        points.to(h_t_y.dtype).contiguous(),
        num_iter,
        float(beta),
        float(es),
        float(prec),
    )


def mmse_pic_loop(
    y_mf: Tensor,
    g: Tensor,
    gr: Tensor,
    llr_a_init: Tensor,
    points: Tensor,
    num_iter: int,
    maxlog: bool,
    epsilon: float,
) -> Tensor:
    """Runs `num_iter` MMSE-PIC self-iterations on arbitrary batch shape.
    Returns extrinsic bit LLRs `[..., S, K]`."""
    batch_shape = llr_a_init.shape[:-2]
    s, num_bits = llr_a_init.shape[-2], llr_a_init.shape[-1]
    n = 2 * s
    n_b = llr_a_init.numel() // (s * num_bits) if s * num_bits > 0 else 0
    ymf_r = torch.view_as_real(y_mf.resolve_conj().reshape(n_b, s).contiguous())
    g_r = torch.view_as_real(g.resolve_conj().reshape(n_b, s, s).contiguous())
    gr_in = gr.reshape(n_b, n, n).to(ymf_r.dtype).contiguous()
    llr_in = llr_a_init.reshape(n_b, s, num_bits).to(ymf_r.dtype).contiguous()
    pts_r = torch.view_as_real(points.resolve_conj().to(y_mf.dtype).contiguous())
    out = _mmse_pic_loop(ymf_r, g_r, gr_in, llr_in, pts_r, num_iter, maxlog, float(epsilon))
    return out.reshape(*batch_shape, s, num_bits)
