"""Batched root finding for a decreasing function.

Follows `expand_bound` and `bisection_method` in Sionna 2.2.1's
`sionna/phy/utils/numerics.py` (kind a, plain PyTorch).

Both work on whole tensors of independent problems at once: `f` is called on a
tensor of candidate points and returns one value per point. They assume `f` is
decreasing, so the root is bracketed by `f(left) >= 0` and `f(right) <= 0`.
"""

from collections.abc import Callable

import torch
from torch import Tensor

__all__ = ["expand_bound", "bisection_method"]


def expand_bound(
    f: Callable[..., Tensor],
    bound: Tensor,
    side: str,
    step_expand: float = 2.0,
    max_n_iter: int = 100,
    **kwargs,
) -> Tensor:
    """Moves `bound` outwards until it brackets the root of the decreasing `f`.

    Step `i` moves by `step_expand**i`, and only the entries that still need it
    move.

    :param side: "left" to move down until `f >= 0`, "right" to move up until `f <= 0`.
    """
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if step_expand <= 1:
        raise ValueError(f"step_expand must be greater than one, got {step_expand}")

    sign = -1.0 if side == "left" else 1.0
    for i in range(max_n_iter):
        value = f(bound, **kwargs)
        needs_move = (value < 0) if side == "left" else (value > 0)
        if not bool(needs_move.any()):
            break
        bound = torch.where(needs_move, bound + sign * abs(step_expand) ** i, bound)

    final = f(bound, **kwargs)
    ok = (final >= 0) if side == "left" else (final <= 0)
    if not bool(ok.all()):
        raise RuntimeError(
            f"the root cannot be bracketed on the {side}; "
            "increase step_expand or max_n_iter"
        )
    return bound


def bisection_method(
    f: Callable[..., Tensor],
    left: Tensor,
    right: Tensor,
    regula_falsi: bool = False,
    expand_to_left: bool = True,
    expand_to_right: bool = True,
    step_expand: float = 2.0,
    eps_x: float = 1e-5,
    eps_y: float = 1e-4,
    max_n_iter: int = 100,
    return_brackets: bool = False,
):
    """Finds the root of a decreasing `f` on `[left, right]`, for every entry at once.

    :param regula_falsi: take the x-intercept of the chord instead of the midpoint.
    :param expand_to_left, expand_to_right: widen the bracket first if the root is outside it.
    :param eps_x, eps_y: stop once every bracket is narrower than `eps_x` or every
        `|f|` is below `eps_y`.
    :return: `(x, f(x))`, plus the final `(left, right)` if `return_brackets`.
    """
    if not bool((left <= right).all()):
        raise ValueError("left must be <= right")

    if expand_to_left:
        left = expand_bound(f, left, "left", step_expand, max_n_iter)
    else:
        left = torch.where(f(right) > 0, right, left)
    if expand_to_right:
        right = expand_bound(f, right, "right", step_expand, max_n_iter)
    else:
        right = torch.where(f(left) < 0, left, right)

    def next_x(left: Tensor, right: Tensor) -> Tensor:
        if not regula_falsi:
            return (left + right) / 2
        f_left, f_right = f(left), f(right)
        return torch.where(right > left, (left * f_right - right * f_left) / (f_right - f_left), left)

    x = next_x(left, right)
    f_x = f(x)
    for _ in range(max_n_iter):
        if bool(((right - left).abs() < eps_x).logical_or(f_x.abs() < eps_y).all()):
            break
        x = next_x(left, right)
        f_x = f(x)
        # f is decreasing: a non-negative value lies left of the root, and vice versa.
        left = torch.where(f_x >= 0, x, left)
        right = torch.where(f_x <= 0, x, right)

    return (x, f_x, left, right) if return_brackets else (x, f_x)
