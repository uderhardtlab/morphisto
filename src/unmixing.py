"""
src/unmixing.py
Spectral unmixing algorithms: NNLS, Least-Squares, NMF, Tikhonov.
GPU-accelerated where possible (CuPy), with vectorized CPU fallback.
All operate on (C, Z, Y, X) Dask arrays; process in Z-slabs.
"""

from __future__ import annotations
import numpy as np
import dask.array as da
import scipy.optimize as opt
from sklearn.decomposition import NMF
from tqdm.notebook import tqdm

CHUNK_Z_DEFAULT = 16
_NNLS_GPU_BATCH = 1 << 16  # voxels per GPU kernel launch

# -- GPU availability ----------------------------------------------------------

try:
    import cupy as cp

    _HAS_GPU = True
except ImportError:
    _HAS_GPU = False


def has_gpu() -> bool:
    """Return True if CuPy is available and a CUDA device is accessible."""
    if not _HAS_GPU:
        return False
    try:
        cp.cuda.Device(0).compute_capability
        return True
    except cp.cuda.runtime.CUDARuntimeError:
        return False


# -- projected-gradient NNLS (vectorized) -------------------------------------

def _nnls_projected_gradient_cpu(
    A: np.ndarray, Y: np.ndarray, max_iter: int = 200, tol: float = 1e-6,
) -> np.ndarray:
    """
    Vectorized projected-gradient NNLS on CPU.

    Parameters
    ----------
    A : (C, M)
        Mixing matrix.
    Y : (C, N)
        Observed spectra (N voxels).

    Returns
    -------
    X : (M, N)
        Non-negative abundances.
    """
    AtA = A.T @ A
    AtY = A.T @ Y
    L = np.linalg.norm(AtA, ord=2)
    step = 1.0 / L

    X = np.maximum(AtY * step, 0)  # warm start
    X_prev = X.copy()
    t = 1.0
    for _ in range(max_iter):
        grad = AtA @ X - AtY
        X_new = np.maximum(X - step * grad, 0)
        delta = np.abs(X_new - X).max()
        scale = np.abs(X_new).max() + 1e-12
        if delta / scale < tol:
            X = X_new
            break
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_new
        X_momentum = X_new + momentum * (X_new - X_prev)
        X_prev = X_new
        X = np.maximum(X_momentum, 0)  # project after momentum
        t = t_new
    return X.astype(np.float32)


def _nnls_projected_gradient_gpu(
    A: np.ndarray, Y: np.ndarray, max_iter: int = 200, tol: float = 1e-6,
) -> np.ndarray:
    """
    Vectorized projected-gradient NNLS on GPU via CuPy.

    Parameters
    ----------
    A : (C, M)
        Mixing matrix (host).
    Y : (C, N)
        Observed spectra (host).

    Returns
    -------
    X : (M, N)
        Non-negative abundances (host, float32).
    """
    A_d = cp.asarray(A, dtype=cp.float32)
    AtA = A_d.T @ A_d
    L = float(cp.linalg.norm(AtA, ord=2))
    step = 1.0 / L
    AtY = A_d.T @ cp.asarray(Y, dtype=cp.float32)

    X = cp.maximum(AtY * step, 0)
    X_prev = X.copy()
    t = 1.0
    for _ in range(max_iter):
        grad = AtA @ X - AtY
        X_new = cp.maximum(X - step * grad, 0)
        delta = float(cp.max(cp.abs(X_new - X)))
        scale = float(cp.max(cp.abs(X_new))) + 1e-12
        if delta / scale < tol:
            X = X_new
            break
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_new
        X_momentum = X_new + momentum * (X_new - X_prev)
        X_prev = X_new
        X = cp.maximum(X_momentum, 0)  # project after momentum
        t = t_new
    return cp.asnumpy(X).astype(np.float32)


# -- slab-level solvers --------------------------------------------------------

def _lstsq_slab(slab: np.ndarray, A: np.ndarray, **_kw) -> np.ndarray:
    """Unconstrained least squares on a single Z-slab."""
    C, Z, Y, X = slab.shape
    flat = slab.reshape(C, -1)
    result, *_ = np.linalg.lstsq(A, flat, rcond=None)
    return result.reshape(-1, Z, Y, X).astype(np.float32)


def _tikhonov_slab(
    slab: np.ndarray, A: np.ndarray, *, alpha: float = 0.01, **_kw,
) -> np.ndarray:
    """Non-negative Tikhonov-regularised least squares on a single Z-slab."""
    C, Z, Y, X = slab.shape
    M = A.shape[1]
    flat = slab.reshape(C, -1).astype(np.float32)
    AtA_reg = A.T @ A + alpha * np.eye(M, dtype=np.float32)
    AtY = A.T @ flat
    L = float(np.linalg.norm(AtA_reg, ord=2))
    step = 1.0 / L
    Xv = np.maximum(AtY * step, 0)
    Xv_prev = Xv.copy()
    t = 1.0
    for _ in range(300):
        grad = AtA_reg @ Xv - AtY
        Xv_new = np.maximum(Xv - step * grad, 0)
        delta = np.abs(Xv_new - Xv).max()
        scale = np.abs(Xv_new).max() + 1e-12
        if delta / scale < 1e-6:
            Xv = Xv_new
            break
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_new
        Xv_momentum = Xv_new + momentum * (Xv_new - Xv_prev)
        Xv_prev = Xv_new
        Xv = np.maximum(Xv_momentum, 0)
        t = t_new
    return Xv.reshape(M, Z, Y, X).astype(np.float32)


def _nnls_slab(slab: np.ndarray, A: np.ndarray, **_kw) -> np.ndarray:
    """
    Non-negative least squares -- dispatches to GPU or vectorized CPU.
    Falls back to CPU transparently on GPU errors (OOM, driver).
    """
    C, Z, Y, X = slab.shape
    M = A.shape[1]
    flat = slab.reshape(C, -1).astype(np.float32)

    if has_gpu():
        try:
            N = flat.shape[1]
            out = np.empty((M, N), dtype=np.float32)
            for i in range(0, N, _NNLS_GPU_BATCH):
                batch = flat[:, i : i + _NNLS_GPU_BATCH]
                out[:, i : i + _NNLS_GPU_BATCH] = (
                    _nnls_projected_gradient_gpu(A, batch)
                )
            return out.reshape(M, Z, Y, X)
        except Exception:
            # GPU failed (OOM, driver issue) -- fall through to CPU
            pass

    return _nnls_projected_gradient_cpu(A, flat).reshape(M, Z, Y, X)


def _nnls_slab_scipy(slab: np.ndarray, A: np.ndarray, **_kw) -> np.ndarray:
    """Per-voxel scipy NNLS. Slow reference implementation."""
    C, Z, Y, X = slab.shape
    flat = slab.reshape(C, -1).T
    M = A.shape[1]
    out = np.zeros((flat.shape[0], M), dtype=np.float32)
    for v in range(flat.shape[0]):
        out[v], _ = opt.nnls(A, flat[v])
    return out.T.reshape(M, Z, Y, X)


# -- Poisson-weighted NNLS -----------------------------------------------------

def _nnls_weighted_cpu(
    A: np.ndarray,        # (C, M)
    Y: np.ndarray,        # (C, N)
    offset: float = 10.0,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> np.ndarray:
    C, N = Y.shape
    M = A.shape[1]
    # Per-voxel weights: (C, N)
    W = 1.0 / np.sqrt(np.maximum(Y, 0) + offset)
    # Weighted observations and mixing matrix per-voxel:
    # WY = W * Y  (C, N),  WA_col = W * A[:, j] for each j
    WY = W * Y  # (C, N)

    # Precompute A^T W^2 A and A^T W^2 y per voxel is too expensive.
    # Instead, use a *mean* weight matrix for the Lipschitz constant
    # and do per-voxel gradient with exact weights.
    # Gradient of 0.5 * ||W(Ax - y)||^2 w.r.t. x:
    #   grad = A^T (W^2 * (Ax - y))

    # Lipschitz constant: use 95th percentile W^2 for tighter step size
    W2_bound = float(np.percentile(W, 95)) ** 2
    AtA_upper = A.T @ A * W2_bound
    L = float(np.linalg.norm(AtA_upper, ord=2))
    step = 1.0 / L

    X = np.zeros((M, N), dtype=np.float32)
    X_prev = X.copy()
    t = 1.0
    for _ in range(max_iter):
        residual = A @ X - Y          # (C, N)
        W2_res = (W * W) * residual   # (C, N) element-wise
        grad = A.T @ W2_res           # (M, N)
        X_new = np.maximum(X - step * grad, 0)
        delta = np.abs(X_new - X).max()
        scale = np.abs(X_new).max() + 1e-12
        if delta / scale < tol:
            X = X_new
            break
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_new
        X_momentum = X_new + momentum * (X_new - X_prev)
        X_prev = X_new
        X = np.maximum(X_momentum, 0)  # project after momentum
        t = t_new
    return X.astype(np.float32)


def _nnls_weighted_gpu(
    A: np.ndarray,        # (C, M)
    Y: np.ndarray,        # (C, N)
    offset: float = 10.0,
    max_iter: int = 300,
    tol: float = 1e-6,
) -> np.ndarray:
    """Poisson-weighted NNLS on GPU via CuPy."""
    A_d = cp.asarray(A, dtype=cp.float32)
    Y_d = cp.asarray(Y, dtype=cp.float32)
    C, N = Y_d.shape
    M = A_d.shape[1]

    W = 1.0 / cp.sqrt(cp.maximum(Y_d, 0) + offset)
    W2_bound = float(cp.percentile(W.ravel(), 95)) ** 2
    AtA_upper = A_d.T @ A_d * W2_bound
    L = float(cp.linalg.norm(AtA_upper, ord=2))
    step = 1.0 / L

    X = cp.zeros((M, N), dtype=cp.float32)
    X_prev = X.copy()
    t = 1.0
    for _ in range(max_iter):
        residual = A_d @ X - Y_d
        W2_res = (W * W) * residual
        grad = A_d.T @ W2_res
        X_new = cp.maximum(X - step * grad, 0)
        delta = float(cp.max(cp.abs(X_new - X)))
        scale = float(cp.max(cp.abs(X_new))) + 1e-12
        if delta / scale < tol:
            X = X_new
            break
        t_new = (1.0 + np.sqrt(1.0 + 4.0 * t * t)) / 2.0
        momentum = (t - 1.0) / t_new
        X_momentum = X_new + momentum * (X_new - X_prev)
        X_prev = X_new
        X = cp.maximum(X_momentum, 0)  # project after momentum
        t = t_new
    return cp.asnumpy(X).astype(np.float32)


def _nnls_weighted_slab(slab, A, *, offset=10.0, **_kw):
    C, Z, Y, X = slab.shape
    M = A.shape[1]
    flat = slab.reshape(C, -1).astype(np.float32)

    if has_gpu():
        try:
            N = flat.shape[1]
            out = np.empty((M, N), dtype=np.float32)
            for i in range(0, N, _NNLS_GPU_BATCH):
                batch = flat[:, i : i + _NNLS_GPU_BATCH]
                out[:, i : i + _NNLS_GPU_BATCH] = (
                    _nnls_weighted_gpu(A, batch, offset=offset)
                )
            return out.reshape(M, Z, Y, X)
        except Exception:
            pass

    return _nnls_weighted_cpu(A, flat, offset=offset).reshape(M, Z, Y, X)


# -- public runners ------------------------------------------------------------

def _run_slab_method(
    volume: da.Array,
    A: np.ndarray,
    fn,
    label: str,
    chunk_z: int,
    **solver_kw,
) -> np.ndarray:
    """
    Process volume slab-by-slab with *fn*.

    Parameters
    ----------
    volume : da.Array
        (C, Z, Y, X) lazy volume.
    A : np.ndarray
        (C, M) mixing matrix.
    fn : callable
        Slab solver ``fn(slab, A, **solver_kw) -> (M, Z', Y, X)``.
    label : str
        Progress bar label.
    chunk_z : int
        Z-slab thickness.
    **solver_kw
        Forwarded to *fn*.
    """
    C, Z, Y, X = volume.shape
    M = A.shape[1]
    out = np.zeros((M, Z, Y, X), dtype=np.float32)
    edges = list(range(0, Z, chunk_z)) + [Z]
    for i in tqdm(range(len(edges) - 1), desc=f"  {label}", leave=False):
        z0, z1 = edges[i], edges[i + 1]
        slab = volume[:, z0:z1].compute().astype(np.float32)
        out[:, z0:z1] = fn(slab, A, **solver_kw)
    return out


def run_lstsq(
    volume: da.Array, A: np.ndarray, chunk_z: int = CHUNK_Z_DEFAULT,
) -> np.ndarray:
    """Unconstrained least squares. Fast; may produce negative abundances."""
    return _run_slab_method(volume, A, _lstsq_slab, "LstSq", chunk_z)


def run_tikhonov(
    volume: da.Array,
    A: np.ndarray,
    chunk_z: int = CHUNK_Z_DEFAULT,
    alpha: float = 0.01,
) -> np.ndarray:
    """
    Tikhonov-regularised least squares.

    Parameters
    ----------
    alpha : float
        Regularisation strength. Increase for ill-conditioned mixing matrices.
    """
    return _run_slab_method(
        volume, A, _tikhonov_slab, f"Tikhonov(a={alpha})", chunk_z,
        alpha=alpha,
    )


def run_nnls(
    volume: da.Array, A: np.ndarray, chunk_z: int = CHUNK_Z_DEFAULT,
) -> np.ndarray:
    """
    Non-negative least squares via projected gradient descent.
    Uses GPU (CuPy) when available, vectorized CPU otherwise.
    """
    backend = "GPU" if has_gpu() else "CPU-vectorized"
    print(f"  NNLS backend: {backend}")
    return _run_slab_method(volume, A, _nnls_slab, "NNLS", chunk_z)


def run_nnls_scipy(
    volume: da.Array, A: np.ndarray, chunk_z: int = CHUNK_Z_DEFAULT,
) -> np.ndarray:
    """Per-voxel scipy NNLS. Kept as a slow reference baseline."""
    return _run_slab_method(volume, A, _nnls_slab_scipy, "NNLS-scipy", chunk_z)


def run_nnls_weighted(
    volume: da.Array,
    A: np.ndarray,
    chunk_z: int = CHUNK_Z_DEFAULT,
    offset: float = 10.0,
) -> np.ndarray:
    """Poisson-weighted NNLS. Best for confocal spectral data."""
    backend = "GPU" if has_gpu() else "CPU-vectorized"
    print(f"  Weighted NNLS backend: {backend}, offset={offset}")
    return _run_slab_method(
        volume, A, _nnls_weighted_slab, "wNNLS", chunk_z, offset=offset,
    )


def run_nmf(
    volume: da.Array,
    A: np.ndarray,
    chunk_z: int = CHUNK_Z_DEFAULT,
    z_sample_stride: int = 8,
) -> tuple[np.ndarray, NMF]:
    """
    NMF seeded from the mixing matrix A.

    sklearn NMF decomposes X (n_vox, C) ~ W (n_vox, M) @ H (M, C).
    H rows are component spectra -- initialised from A^T so learned
    components track the known fluorophores instead of drifting.
    Returns (unmixed array, fitted NMF model).
    """
    C, Z, Y, X = volume.shape
    M = A.shape[1]

    # Fit on Z subsample (memory-safe)
    sample = volume[:, :: max(1, Z // z_sample_stride)].compute().astype(np.float32)
    flat_s = np.clip(sample.reshape(C, -1).T, 0, None)  # (n_vox, C)
    n_vox = flat_s.shape[0]

    # H_init (M, C): component spectra seeded from mixing matrix
    H_init = np.clip(A.T.astype(np.float64), 1e-6, None)
    # W_init (n_vox, M): abundances via least-squares warm start
    W_init = np.clip(
        np.linalg.lstsq(H_init.T, flat_s.T, rcond=None)[0].T,
        1e-6,
        None,
    )

    model = NMF(
        n_components=M, init="custom", max_iter=500, random_state=42,
    )
    model.fit_transform(flat_s, W=W_init, H=H_init)

    # Transform full volume slab by slab
    out = np.zeros((M, Z, Y, X), dtype=np.float32)
    edges = list(range(0, Z, chunk_z)) + [Z]
    for i in tqdm(range(len(edges) - 1), desc="  NMF", leave=False):
        z0, z1 = edges[i], edges[i + 1]
        slab = volume[:, z0:z1].compute().astype(np.float32)
        flat = np.clip(slab.reshape(C, -1).T, 0, None)
        out[:, z0:z1] = model.transform(flat).T.reshape(M, z1 - z0, Y, X)

    return out, model


def run_subtraction(
    volume: da.Array,
    spectra_dict: dict,
    fluorophore_labels: list[str],
    chunk_z: int = CHUNK_Z_DEFAULT,
) -> np.ndarray:
    """Spectral subtraction: assign each channel to its dominant fluorophore,
    then subtract estimated bleed-through from overlapping channels.

    This is simpler than full unmixing and works well when fluorophores
    have clear peak channels but moderate overlap (e.g., CD34/DRAQ7).

    For each fluorophore, identifies its peak channel, estimates its
    contribution to other channels using the reference spectrum ratios,
    and subtracts those contributions.

    Parameters
    ----------
    volume : da.Array
        (C, Z, Y, X) spectral volume.
    spectra_dict : dict
        {label: spectrum_array} from ROI extraction.
    fluorophore_labels : list[str]
        Ordered fluorophore names.
    chunk_z : int
        Z-slices per processing chunk.

    Returns
    -------
    result : np.ndarray
        (M, Z, Y, X) unmixed volume, one channel per fluorophore.
    """
    C, Z, Y, X = volume.shape
    M = len(fluorophore_labels)

    # Debug: print actual spectra received
    for l in fluorophore_labels:
        s = spectra_dict[l]
        print(f"  RAW {l}: {np.array(s).round(1)} (peak=ch{np.argmax(s)})")

    # Build spectra matrix from raw values
    A = np.column_stack([spectra_dict[l] for l in fluorophore_labels])
    # For each fluorophore, find its peak channel
    peak_ch = A.argmax(axis=0)  # (M,)

    # Build subtraction ratios: for each fluorophore j,
    # ratio[i, j] = A[i, j] / A[peak_ch[j], j]
    # This is how much channel i gets from fluorophore j,
    # relative to fluorophore j's peak channel
    ratios = np.zeros_like(A)
    for j in range(M):
        peak_val = A[peak_ch[j], j]
        if peak_val > 0:
            ratios[:, j] = A[:, j] / peak_val

    print(f"Spectral subtraction: {M} fluorophores")
    for j, label in enumerate(fluorophore_labels):
        print(f"  {label}: peak=ch{peak_ch[j]} "
              f"ratios={ratios[:, j].round(3)}")

    # Strategy: for well-separated fluorophores, use peak channel directly.
    # For overlapping pairs (cosine similarity > 0.7), solve a local
    # 2-channel system using their two most discriminating channels.

    # Identify overlapping pairs
    A_norm = A / (np.linalg.norm(A, axis=0, keepdims=True) + 1e-10)
    overlap = A_norm.T @ A_norm
    overlap_pairs = []
    for j in range(M):
        for k in range(j + 1, M):
            if overlap[j, k] > 0.7:
                overlap_pairs.append((j, k))
    if overlap_pairs:
        pair_names = [(fluorophore_labels[j], fluorophore_labels[k])
                      for j, k in overlap_pairs]
        print(f"  Overlapping pairs (>0.7): {pair_names}")
        print(f"  These will be solved via 2-channel linear system")

    # For overlapping pairs, find the 2 channels with max discrimination
    pair_solve_info = {}
    for j, k in overlap_pairs:
        # Use the two channels where the ratio A[ch,j]/A[ch,k] differs
        # most -- these give maximum discrimination
        ratio_jk = A[:, j] / (A[:, k] + 1e-10)
        ratio_kj = A[:, k] / (A[:, j] + 1e-10)
        # Channel where j dominates most over k, and vice versa
        ch_j_dom = np.argmax(ratio_jk)
        ch_k_dom = np.argmax(ratio_kj)
        best_chs = np.array([ch_j_dom, ch_k_dom])
        if best_chs[0] == best_chs[1]:
            # Fallback: use peak channels
            best_chs = np.array([peak_ch[j], peak_ch[k]])
            if best_chs[0] == best_chs[1]:
                # Same peak -- use peak + second most different
                diff = np.abs(A[:, j] / (A[:, j].max() + 1e-10) -
                              A[:, k] / (A[:, k].max() + 1e-10))
                diff[best_chs[0]] = -1
                best_chs = np.array([peak_ch[j], np.argmax(diff)])
        A_2x2 = A[np.ix_(best_chs, [j, k])]
        pair_solve_info[(j, k)] = (best_chs, A_2x2)
        print(f"    {fluorophore_labels[j]}/{fluorophore_labels[k]}: "
              f"using ch{best_chs[0]},ch{best_chs[1]}  "
              f"A_2x2={A_2x2.round(1)}")

    in_pair = set()
    for j, k in overlap_pairs:
        in_pair.add(j)
        in_pair.add(k)

    result = np.zeros((M, Z, Y, X), dtype=np.float32)
    n_chunks = (Z + chunk_z - 1) // chunk_z

    for zi in tqdm(range(0, Z, chunk_z), total=n_chunks, desc="Subtraction"):
        z1 = min(zi + chunk_z, Z)
        slab = volume[:, zi:z1].compute().astype(np.float64)
        shape_zyx = slab.shape[1:]
        estimates = np.zeros((M,) + shape_zyx, dtype=np.float64)

        # Simple fluorophores: peak channel minus bleed from others
        for j in range(M):
            if j in in_pair:
                continue
            estimates[j] = slab[peak_ch[j]].copy()

        # Overlapping pairs: solve 2x2 system per voxel (vectorized)
        for j, k in overlap_pairs:
            best_chs, A_2x2 = pair_solve_info[(j, k)]
            # Extract the 2 discriminating channels
            y_2ch = slab[best_chs]  # (2, dz, Y, X)
            flat = y_2ch.reshape(2, -1)  # (2, N)
            # Solve: A_2x2 @ x = y  =>  x = pinv(A_2x2) @ y
            pinv = np.linalg.pinv(A_2x2)  # (2, 2)
            x_flat = pinv @ flat  # (2, N) -- abundance scale [0, ~1]
            np.clip(x_flat, 0, None, out=x_flat)
            # Rescale abundance back to intensity:
            # multiply by peak intensity so output matches raw channel scale
            estimates[j] = (x_flat[0] * A[peak_ch[j], j]).reshape(shape_zyx)
            estimates[k] = (x_flat[1] * A[peak_ch[k], k]).reshape(shape_zyx)

        # Subtract remaining cross-talk for simple fluorophores
        for j in range(M):
            if j in in_pair:
                continue
            for k in range(M):
                if k == j:
                    continue
                bleed = ratios[peak_ch[j], k]
                if bleed > 0.05:
                    estimates[j] -= bleed * estimates[k]
            np.clip(estimates[j], 0, None, out=estimates[j])

        result[:, zi:z1] = estimates.astype(np.float32)

    return result


def run_all(
    volume: da.Array, A: np.ndarray, chunk_z: int = CHUNK_Z_DEFAULT,
) -> dict[str, np.ndarray]:
    """Run NNLS, LstSq, and NMF; return results dict."""
    print("NNLS ...")
    nnls = run_nnls(volume, A, chunk_z)
    print("Least-Squares ...")
    lstsq = run_lstsq(volume, A, chunk_z)
    print("NMF ...")
    nmf, _ = run_nmf(volume, A, chunk_z)
    print("All three methods complete.")
    return {"NNLS": nnls, "LstSq": lstsq, "NMF": nmf}


# -- one method by name, channel separation (notebook B) ------------------------

METHODS = ("NNLS", "wNNLS", "LstSq", "Tikhonov", "NMF")


def run_method(
    volume: da.Array,
    A: np.ndarray,
    method: str,
    chunk_z: int = CHUNK_Z_DEFAULT,
    offset: float = 10.0,
    alpha: float = 0.01,
) -> np.ndarray:
    """Unmix with one method by its name in notebook B (:data:`METHODS`).

    *offset* is used by ``wNNLS``, *alpha* by ``Tikhonov``; ``NMF`` returns
    its abundances only.  Another name runs ``run_<name>`` (NNLS if none).
    The ``run_*`` functions are looked up when called, so the run record's
    hooks on them see every run.
    """
    if method == "wNNLS":
        return run_nnls_weighted(volume, A, chunk_z=chunk_z, offset=offset)
    if method == "Tikhonov":
        return run_tikhonov(volume, A, chunk_z=chunk_z, alpha=alpha)
    if method == "NMF":
        return run_nmf(volume, A, chunk_z=chunk_z)[0]
    runner = globals().get(f"run_{method.lower()}", run_nnls)
    return runner(volume, A, chunk_z=chunk_z)


def separation_mask(
    ch_a: np.ndarray,
    ch_b: np.ndarray,
    mode: str = "Ratio (A/B)",
    ratio_thresh: float = 0.3,
    sam_thresh: float = 25.0,
    smooth_sigma: float = 2.0,
    bright_pctl: float = 50.0,
    min_size: int = 50,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Where channel A dominates channel B (two unmixed abundances, Z Y X).

    Both are smoothed (Gaussian *smooth_sigma*, 0 = none); *mode* ``Ratio``
    keeps A where A / B > *ratio_thresh*, otherwise (``SAM``) where the angle
    of (A, B) to the pure-A axis is below *sam_thresh* degrees.  Only voxels
    brighter than the *bright_pctl* percentile of A + B (of the voxels > 0)
    count; blobs smaller than *min_size* pixels go, slice by slice.

    Returns
    -------
    a_mask : bool array
        A-dominant voxels (the clean A keeps them, the clean B loses them).
    score : float array
        The ratio map (high = A) or the angle map (low = A).
    bright : bool array
        The voxels above the brightness floor.
    """
    from scipy.ndimage import gaussian_filter

    ch_a = np.asarray(ch_a).astype(np.float32)
    ch_b = np.asarray(ch_b).astype(np.float32)
    if smooth_sigma > 0:
        ch_a_s = gaussian_filter(ch_a, sigma=smooth_sigma)
        ch_b_s = gaussian_filter(ch_b, sigma=smooth_sigma)
    else:
        ch_a_s, ch_b_s = ch_a, ch_b

    if "Ratio" in mode:
        score = ch_a_s / (ch_b_s + 1e-6)
        a_mask = score > ratio_thresh
    else:
        norm = np.sqrt(ch_a_s ** 2 + ch_b_s ** 2) + 1e-10
        score = np.degrees(np.arccos(np.clip(ch_a_s / norm, -1, 1)))
        a_mask = score < sam_thresh

    total = ch_a_s + ch_b_s
    floor = np.percentile(total[total > 0], bright_pctl) if (total > 0).any() else 0
    bright = total > floor
    a_mask = a_mask & bright

    if min_size > 0:
        from skimage.morphology import remove_small_objects
        for z in range(a_mask.shape[0]):
            a_mask[z] = remove_small_objects(a_mask[z], min_size=min_size)
    return a_mask, score, bright
