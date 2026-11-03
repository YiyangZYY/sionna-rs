"""Linear block code construction: alist files, systematic forms, G <-> H, regular LDPC.

Follows `sionna/phy/fec/coding.py` in Sionna 2.2.1 (kind py, NumPy). All
matrices are binary NumPy arrays: a generator matrix `G` is `[k, n]`, a
parity-check matrix `H` is `[n - k, n]`, and `H G^T = 0` (mod 2).

Unlike Sionna, `generate_reg_ldpc` takes a `seed` (or a NumPy `Generator`)
instead of reading a global RNG.
"""

import warnings
from pathlib import Path

import numpy as np

__all__ = ["load_parity_check_examples", "alist2mat", "load_alist", "make_systematic",
           "gm2pcm", "pcm2gm", "verify_gm_pcm", "generate_reg_ldpc"]

_EXAMPLE_CODES = Path(__file__).parent / "ldpc" / "data" / "example_codes.npz"


def load_parity_check_examples(pcm_id: int, verbose: bool = False):
    """One of five example codes: 0 the (7,4) Hamming code, 1 the (63,45) BCH
    code, 2 the (127,106) BCH code, 3 a (100,50) random LDPC code, 4 the
    (648,324) 802.11n LDPC code.

    Returns `(pcm, k, n, coderate)`.
    """
    with np.load(_EXAMPLE_CODES) as codes:
        pcm = np.array(codes[f"pcm_{pcm_id}"])
    n = int(pcm.shape[1])
    k = int(n - pcm.shape[0])
    if verbose:
        print(f"\nn: {n}, k: {k}, coderate: {k / n:.3f}")
    return pcm, k, n, k / n


def load_alist(path: str) -> list[list[int]]:
    """Read an alist file (MacKay's format) into a list of integer rows."""
    with open(path, encoding="utf-8") as reader:
        return [row for row in ([int(w) for w in line.split()] for line in reader) if row]


def alist2mat(alist: list[list[int]], verbose: bool = True):
    """The parity-check matrix of an alist, as `(pcm, k, n, coderate)`.

    The alist lists, per variable node and then per check node, the
    (1-based) indices of its neighbours. The check-node half is redundant;
    if it is missing the matrix is rebuilt from the variable-node half alone,
    with a warning, and if present it must agree.
    """
    if len(alist) <= 4:
        raise ValueError("Invalid alist format.")
    n, m = alist[0][0], alist[0][1]
    v_max, c_max = alist[1][0], alist[1][1]
    vn_profile, cn_profile = alist[2], alist[3]
    if (np.sum(vn_profile) != np.sum(cn_profile) or np.max(vn_profile) != v_max
            or np.max(cn_profile) != c_max):
        raise ValueError("Invalid alist format.")
    if len(alist) == len(vn_profile) + 4:
        warnings.warn(".alist does not contain (redundant) CN perspective. Recovering "
                      "parity-check matrix from VN only. Please verify the correctness of the "
                      "results manually.", UserWarning, stacklevel=2)
        vn_only = True
    elif len(alist) != len(vn_profile) + len(cn_profile) + 4:
        raise ValueError("Invalid alist format.")
    else:
        vn_only = False

    pcm = np.zeros((m, n))
    num_edges = 0
    for v in range(n):
        for i in range(vn_profile[v]):
            pcm[alist[4 + v][i] - 1, v] = 1
            num_edges += 1
    if not vn_only:
        for c in range(m):
            for i in range(cn_profile[c]):
                if pcm[c, alist[4 + n + c][i] - 1] != 1:
                    raise ValueError("Inconsistent alist: CN and VN perspectives disagree.")
    k = n - m
    if verbose:
        print("Number of variable nodes (columns): ", n)
        print("Number of check nodes (rows): ", m)
        print("Number of information bits per cw: ", k)
        print("Number edges: ", num_edges)
        print("Max. VN degree: ", v_max)
        print("Max. CN degree: ", c_max)
        print("VN degree: ", vn_profile)
        print("CN degree: ", cn_profile)
    return pcm, k, n, k / n


def make_systematic(mat: np.ndarray, is_pcm: bool = False):
    """Bring a full-rank `[m, n]` binary matrix to `[I_m | P]` by Gauss-Jordan.

    Rows are combined freely; columns are only swapped when a pivot cannot be
    found otherwise, and every swap is returned, so the caller can undo them.
    With `is_pcm` the identity is moved to the right, `[P | I_m]`, as a
    parity-check matrix wants. Returns `(mat, column_swaps)`.
    """
    m, n = mat.shape
    if m > n:
        raise ValueError("Invalid matrix dimensions.")
    if is_pcm and np.any(np.sum(mat, axis=0) == 0):
        warnings.warn("All-zero column in parity-check matrix detected. It seems as if the "
                      "code contains unprotected nodes.", UserWarning, stacklevel=2)
    mat = np.copy(mat).astype(bool)
    column_swaps = []

    # Forward elimination, finding a pivot by a row swap or else a column swap.
    for c in range(m):
        found = mat[c, c]
        if not found:
            for r in range(c + 1, m):
                if mat[r, c]:
                    mat[[c, r]] = mat[[r, c]]
                    found = True
                    break
        if not found:
            for cc in range(c + 1, n):
                if mat[c, cc]:
                    mat[:, [c, cc]] = mat[:, [cc, c]]
                    column_swaps.append([c, cc])
                    found = True
                    break
        if not found:
            raise ValueError("Could not succeed; mat is not full rank?")
        for r in range(c + 1, m):
            if mat[r, c]:
                mat[r, :] ^= mat[c, :]
    # Back substitution.
    for c in range(m - 1, -1, -1):
        for r in range(c - 1, -1, -1):
            if mat[r, c]:
                mat[r, :] ^= mat[c, :]
    if not np.array_equal(mat[:, :m], np.eye(m)):
        raise RuntimeError("Internal error, could not find systematic matrix.")

    if is_pcm:
        for i in range(n - 1, n - 1 - m, -1):
            j = i - (n - m)
            mat[:, [i, j]] = mat[:, [j, i]]
            column_swaps.append([i, j])
    return mat.astype(int), column_swaps


def gm2pcm(gm: np.ndarray, verify_results: bool = True) -> np.ndarray:
    """The parity-check matrix `[n - k, n]` of a generator matrix `[k, n]`.

    From `G = [I | P]` follows `H = [P^T | I]`; the column swaps of the
    systematic form are then undone.
    """
    k, n = gm.shape
    if k >= n:
        raise ValueError("Invalid matrix dimensions.")
    gm_sys, swaps = make_systematic(gm, is_pcm=False)
    pcm = np.concatenate((gm_sys[:, -(n - k):].T, np.eye(n - k)), axis=1)
    for a, b in reversed(swaps):
        pcm[:, [a, b]] = pcm[:, [b, a]]
    if verify_results and not verify_gm_pcm(gm=gm, pcm=pcm):
        raise RuntimeError("Resulting parity-check matrix does not match to generator matrix.")
    return pcm


def pcm2gm(pcm: np.ndarray, verify_results: bool = True) -> np.ndarray:
    """A generator matrix `[k, n]` of a parity-check matrix `[n - k, n]`.

    From `H = [P | I]` follows `G = [I | P^T]`; the column swaps of the
    systematic form are then undone.
    """
    n = pcm.shape[1]
    k = n - pcm.shape[0]
    if k >= n:
        raise ValueError("Invalid matrix dimensions.")
    pcm_sys, swaps = make_systematic(pcm, is_pcm=True)
    gm = np.concatenate((np.eye(k), pcm_sys[:, :k].T), axis=1)
    for a, b in reversed(swaps):
        gm[:, [a, b]] = gm[:, [b, a]]
    if verify_results and not verify_gm_pcm(gm=gm, pcm=pcm):
        raise RuntimeError("Resulting parity-check matrix does not match to generator matrix.")
    return gm


def verify_gm_pcm(gm: np.ndarray, pcm: np.ndarray) -> bool:
    """Whether `H G^T = 0` (mod 2), i.e. `G` and `H` describe the same code."""
    k, n = gm.shape
    if k != pcm.shape[1] - pcm.shape[0] or n != pcm.shape[1]:
        raise ValueError("Inconsistent shape of gm and pcm.")
    if not ((gm == 0) | (gm == 1)).all():
        raise ValueError("gm is not binary.")
    if not ((pcm == 0) | (pcm == 1)).all():
        raise ValueError("pcm is not binary.")
    return np.sum(np.mod(pcm @ gm.T, 2)) == 0


def generate_reg_ldpc(v: int, c: int, n: int, allow_flex_len: bool = True,
                      verbose: bool = True, seed=None):
    """A random regular `(v, c)` LDPC code of length about `n`.

    Every variable node gets `v` edges and every check node `c`, by matching
    shuffled "sockets"; a collision is resolved by reshuffling the unmatched
    rest, up to 200 times. With `allow_flex_len`, `n` grows to the next
    length for which `n v / c` is an integer. Returns `(pcm, k, n, coderate)`.
    """
    if not isinstance(allow_flex_len, bool):
        raise TypeError("allow_flex_len must be bool.")
    rng = seed if isinstance(seed, np.random.Generator) else np.random.default_rng(seed)
    if allow_flex_len:
        for n_mod in range(n, n + 2 * c):
            if np.mod(v / c * n_mod, 1.0) == 0:
                n = n_mod
                if verbose:
                    print("Setting n to: ", n)
                break
    n_c = int(v / c * n)
    k = n - n_c
    v_socks = np.tile(np.arange(n), v)
    c_socks = np.tile(np.arange(n_c), c)
    if verbose:
        print("Number of edges (VN perspective): ", len(v_socks))
        print("Number of edges (CN perspective): ", len(c_socks))
    if len(v_socks) != len(c_socks):
        raise ValueError("Number of edges from VN and CN perspective does not match. "
                         "Consider to (slightly) change n.")
    rng.shuffle(v_socks)
    rng.shuffle(c_socks)

    pcm = np.zeros([n_c, n])
    idx = attempts = 0
    while idx < len(v_socks):
        if pcm[c_socks[idx], v_socks[idx]] == 0:
            pcm[c_socks[idx], v_socks[idx]] = 1
            idx += 1
            attempts = 0
        elif attempts < 199:
            attempts += 1
            rng.shuffle(v_socks[idx:])
            rng.shuffle(c_socks[idx:])
        else:
            warnings.warn("Stopping LDPC generation - no solution found.", RuntimeWarning,
                          stacklevel=2)
            break
    if not (np.sum(pcm, axis=0) == v).all():
        raise RuntimeError("VN degree not always v.")
    if not (np.sum(pcm, axis=1) == c).all():
        raise RuntimeError("CN degree not always c.")
    coderate = 1 - v / c
    if verbose:
        print(f"Generated regular ({v},{c}) LDPC code of length n={n}")
        print(f"Code rate is r={coderate:.3f}.")
    return pcm, k, n, coderate
