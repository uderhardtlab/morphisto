"""
src/fusion_pipeline.py
Register one 3D dataset (a channel of an Imaris ``.ims`` file) onto another
and fuse any number of channels, from any number of files, into one
multi-channel ``.ims`` on the reference grid.

The reference and the moving dataset may be two channels of the same file
(e.g. two staining rounds stored together) or channels of different files
(e.g. a uCT scan and a cleared-lightsheet volume).  A transform is fitted
between one moving channel and one reference channel, stored under a name,
and then applied to any channel of the moving file at fusion time -- or used
as the starting point for registering a further moving channel.

Coordinate convention
---------------------
All registration runs in physical micrometres.  For every volume the frame is
anchored to its own level-0 grid: the centre of the first *full-resolution*
voxel sits at 0.  A pyramid level therefore carries a small positive origin of
``(voxel_level - voxel_level0) / 2`` per axis (2x2 block averaging shifts the
coarse voxel centres by half the size difference).  napari layers must be added
with ``scale=voxel_um`` *and* ``translate=origin_um`` so clicked landmarks live
in the same frame; points layers are created unscaled, so their ``data`` array
is directly in micrometres (z, y, x).

SimpleITK images/transforms use (x, y, z) axis order; every public function
here takes and returns NumPy (z, y, x) arrays and coordinates, converting
internally.  Transforms map fixed (reference) physical points to moving
physical points, which is exactly what ``sitk.Resample`` expects.

Typical sequence (driven by ``notebooks/X_dataset_fusion.ipynb``):

1.  :func:`load_level` both datasets at a working resolution.
2.  :func:`landmark_transform` from paired napari landmarks (similarity;
    the scale factor reports any global size change between acquisitions).
3.  Optional refinement, each step composed onto the current transform:
    :func:`register` (global affine / B-spline on intensities -- mutual
    information across modalities, correlation within one -- or on
    :func:`distance_map` of two masks, "put the shape where it belongs"),
    :func:`refine_local` / :func:`refine_local_bone` (small, ROI-confined
    corrections).
4.  :func:`landmark_error_um` / :func:`checkerboard` for validation.
5.  :func:`save_transform` into the reference file's registry folder;
    :func:`list_transforms` / :func:`load_transform` bring it back.
6.  :func:`fuse_channels_to_ims` -- every requested channel resampled
    through its transform into the reference grid, slab by slab, into one
    ``.ims``.
"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

import h5py
import numpy as np
import SimpleITK as sitk

from ims_writer import ImsGeometry, read_geometry, write_ims_streamed


# ----------------------------------------------------------------------------
# IMS pyramid access
# ----------------------------------------------------------------------------

def _decode(v) -> str:
    if isinstance(v, bytes):
        return v.decode(errors="replace")
    if isinstance(v, np.ndarray):
        return b"".join(v.flat).decode(errors="replace").strip("\x00")
    return str(v)


def _data_path(level: int, channel: int) -> str:
    return f"DataSet/ResolutionLevel {level}/TimePoint 0/Channel {channel}/Data"


def list_levels(path: str | Path, channel: int = 0) -> list[dict]:
    """List pyramid levels of an IMS file.

    Returns
    -------
    list of dict
        Per level: ``level``, ``shape_zyx`` (logical, unpadded),
        ``voxel_um`` (z, y, x) and ``origin_um`` (z, y, x) in the level-0
        anchored frame (see module docstring).
    """
    geom = read_geometry(path)
    shape0 = np.array(geom.shape_zyx, float)
    voxel0 = np.array(geom.voxel_um, float)

    out = []
    with h5py.File(str(path), "r") as f:
        lvl = 0
        while f"DataSet/ResolutionLevel {lvl}" in f:
            grp = f[f"DataSet/ResolutionLevel {lvl}/TimePoint 0/Channel {channel}"]
            shape = np.array([
                int(float(_decode(grp.attrs["ImageSizeZ"]))),
                int(float(_decode(grp.attrs["ImageSizeY"]))),
                int(float(_decode(grp.attrs["ImageSizeX"]))),
            ], float)
            voxel = voxel0 * shape0 / shape
            out.append({
                "level": lvl,
                "shape_zyx": tuple(int(s) for s in shape),
                "voxel_um": tuple(float(v) for v in voxel),
                "origin_um": tuple(float(v) for v in (voxel - voxel0) / 2.0),
            })
            lvl += 1
    return out


def pick_level(path: str | Path, target_um: float, channel: int = 0) -> dict:
    """Pyramid level whose mean voxel size is closest to *target_um*."""
    levels = list_levels(path, channel)
    return min(levels, key=lambda d: abs(float(np.mean(d["voxel_um"])) - target_um))


def full_z_level(path: str | Path, channel: int = 0) -> dict:
    """Coarsest pyramid level that still holds every Z slice of level 0.

    Imaris halves Z only once the XY voxel has caught up with the Z voxel,
    so the first few levels keep the full stack at a fraction of the XY
    size -- the cheapest source for a view with native Z precision.
    """
    levels = list_levels(path, channel)
    nz0 = levels[0]["shape_zyx"][0]
    best = levels[0]
    for d in levels[1:]:
        if d["shape_zyx"][0] < nz0:
            break
        best = d
    return best


def load_binned_xy(
    path: str | Path,
    level: int,
    channel: int,
    target_xy_um: float,
    slab: int = 32,
    log: Callable[[str], None] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Read one level with Z untouched and XY block-averaged to *target_xy_um*.

    The XY bin is the integer factor closest to the target (at least 1);
    a remainder strip narrower than one bin is dropped at the high end.
    Read in Z slabs, so peak memory is the output plus one source slab.

    Returns
    -------
    (volume float32, voxel_um, origin_um)
        In the level-0 anchored frame: a bin of *f* voxels has its centre
        ``(f - 1) / 2`` source voxels in from the source origin.
    """
    info = next(d for d in list_levels(path, channel) if d["level"] == level)
    nz, ny, nx = info["shape_zyx"]
    vz, vy, vx = info["voxel_um"]
    oz, oy, ox = info["origin_um"]
    f = max(1, int(round(float(target_xy_um) / ((vy + vx) / 2.0))))
    by, bx = ny // f, nx // f
    out = np.empty((nz, by, bx), np.float32)
    t0 = time.time()
    with h5py.File(str(path), "r") as h5:
        ds = h5[_data_path(level, channel)]
        for z0 in range(0, nz, slab):
            z1 = min(z0 + slab, nz)
            blk = ds[z0:z1, :by * f, :bx * f].astype(np.float32)
            out[z0:z1] = blk.reshape(z1 - z0, by, f, bx, f).mean(axis=(2, 4))
            if log and (z1 == nz or time.time() - t0 > 10):
                log(f"  full-Z view: {z1}/{nz} slices")
                t0 = time.time()
    voxel = (vz, vy * f, vx * f)
    origin = (oz, oy + (f - 1) * vy / 2.0, ox + (f - 1) * vx / 2.0)
    return out, voxel, origin


def load_level(
    path: str | Path, level: int = 0, channel: int = 0,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Read one (level, channel) volume from an IMS file.

    Returns
    -------
    (volume, voxel_um, origin_um)
        ``volume`` is (Z, Y, X) in the file's dtype, cropped to the logical
        (unpadded) size; ``voxel_um`` / ``origin_um`` are (z, y, x).
    """
    info = next(d for d in list_levels(path, channel) if d["level"] == level)
    nz, ny, nx = info["shape_zyx"]
    with h5py.File(str(path), "r") as f:
        vol = f[_data_path(level, channel)][:nz, :ny, :nx]
    return vol, info["voxel_um"], info["origin_um"]


def count_channels(path: str | Path) -> int:
    with h5py.File(str(path), "r") as f:
        tp = f["DataSet/ResolutionLevel 0/TimePoint 0"]
        return len([k for k in tp.keys() if k.startswith("Channel")])


def value_offset(path: str | Path, default: int = 0) -> int:
    """Stored-value offset of a dataset, from its ``.dicom.json`` sidecar.

    ``dicom_to_ims`` stores signed CT values shifted by a constant (typically
    32768) so they fit uint16; the sidecar records that shift.  Datasets
    without a sidecar -- ordinary fluorescence stacks -- return *default*.
    """
    sidecar = Path(path).with_suffix(".dicom.json")
    if sidecar.exists():
        try:
            mapping = json.loads(sidecar.read_text(encoding="utf-8"))["value_mapping"]
            return int(mapping.get("value_offset", default))
        except Exception:
            pass
    return default


def ct_value_offset(ct_path: str | Path, default: int = 32768) -> int:
    """uCT stored-value offset from the ``.dicom.json`` sidecar, else *default*."""
    return value_offset(ct_path, default=default)


# ----------------------------------------------------------------------------
# NumPy (z, y, x) <-> SimpleITK (x, y, z)
# ----------------------------------------------------------------------------

def to_sitk(
    vol_zyx: np.ndarray,
    voxel_um: Sequence[float],
    origin_um: Sequence[float] = (0.0, 0.0, 0.0),
) -> sitk.Image:
    """Wrap a (Z, Y, X) array as a float32 SimpleITK image in micrometres."""
    img = sitk.GetImageFromArray(np.ascontiguousarray(vol_zyx, dtype=np.float32))
    img.SetSpacing(tuple(float(v) for v in voxel_um[::-1]))
    img.SetOrigin(tuple(float(v) for v in origin_um[::-1]))
    return img


def _mask_to_sitk(mask_zyx: np.ndarray, like: sitk.Image) -> sitk.Image:
    img = sitk.GetImageFromArray(mask_zyx.astype(np.uint8))
    img.CopyInformation(like)
    return img


# ----------------------------------------------------------------------------
# Landmark initialisation (Umeyama similarity fit)
# ----------------------------------------------------------------------------

def compose_affine(
    outer: sitk.Transform, inner: sitk.Transform,
) -> sitk.AffineTransform:
    """Single AffineTransform equal to ``outer(inner(x))``.

    Landmark refinement rounds compose a fixed-frame correction onto the
    current fixed-to-moving transform.  A ``CompositeTransform`` would
    represent that too, but downstream code needs ``GetInverse()`` and a
    plain matrix (restriction warping, saving), so the two affines are
    multiplied out into one.
    """
    def _flat(t):
        if not hasattr(t, "GetMatrix"):
            # translation-only (or composite) stages: fold into an affine first
            t = flatten_affine(t)
            if t is None:
                raise ValueError("compose_affine needs linear transforms")
        a = np.array(t.GetMatrix()).reshape(3, 3)
        c = np.array(t.GetCenter())
        b = c + np.array(t.GetTranslation()) - a @ c
        return a, b

    ao, bo = _flat(outer)
    ai, bi = _flat(inner)
    out = sitk.AffineTransform(3)
    out.SetMatrix((ao @ ai).ravel().tolist())
    out.SetTranslation((ao @ bi + bo).tolist())
    return out


def flatten_affine(transform: sitk.Transform) -> sitk.AffineTransform | None:
    """Collapse a transform (possibly composite) into one AffineTransform.

    :func:`register` returns a ``CompositeTransform``; landmark refinement
    rounds and the local wiggle need a plain affine they can compose with
    and invert.  Every linear stage type (affine, Euler, similarity, versor,
    scale, translation) is folded in; nested composites are flattened
    recursively.  Returns ``None`` when a stage is non-linear (B-spline,
    displacement field) -- the caller then keeps the composite as-is and
    can still resample with it, but not refine it further.

    A composite applies its stages last-added first, i.e.
    ``T_0(T_1(...T_n(x)))``, which is what the fold below reproduces.
    """
    try:
        transform = transform.Downcast()
    except Exception:
        pass
    if isinstance(transform, sitk.CompositeTransform):
        stages = [transform.GetNthTransform(i)
                  for i in range(transform.GetNumberOfTransforms())]
        flat = [flatten_affine(t) for t in stages]
        if not flat or any(f is None for f in flat):
            return None
        out = flat[-1]
        for outer in reversed(flat[:-1]):
            out = compose_affine(outer, out)
        return out
    out = sitk.AffineTransform(3)
    if hasattr(transform, "GetMatrix") and hasattr(transform, "GetCenter"):
        out.SetCenter(transform.GetCenter())
        out.SetMatrix(transform.GetMatrix())
        out.SetTranslation(transform.GetTranslation())
        return out
    if hasattr(transform, "GetOffset"):
        out.SetTranslation(transform.GetOffset())
        return out
    if transform.GetNumberOfParameters() == 0:
        return out                          # identity
    return None


def transform_summary(transform: sitk.Transform) -> dict:
    """Rotation (deg), shift (um), scale and shape change of a whole transform.

    Linear transforms are flattened first (:func:`flatten_affine`) so the
    numbers describe the total map, not its last stage; a non-linear
    transform reports its type name with ``linear=False``.
    """
    flat = flatten_affine(transform)
    if flat is None:
        try:
            kind = transform.Downcast().GetName()
        except Exception:
            kind = transform.GetName()
        return {"kind": kind, "linear": False}
    out = rigid_parts(flat)
    out.update(kind="affine", linear=True,
               mirrored=bool(np.linalg.det(
                   np.array(flat.GetMatrix()).reshape(3, 3)) < 0))
    return out


def landmark_transform(
    pts_fixed_um: np.ndarray, pts_moving_um: np.ndarray,
    allow_reflection: bool = False,
) -> tuple[sitk.AffineTransform, float, float]:
    """Similarity transform (rotation + isotropic scale + translation) from
    paired landmarks, mapping fixed (lightsheet) to moving (uCT) physical
    points.

    Parameters
    ----------
    pts_fixed_um, pts_moving_um : (N, 3) array
        Paired landmark coordinates in micrometres, (z, y, x) order, same
        pairing order in both arrays.  N >= 4, not collinear.
    allow_reflection : bool
        Permit a mirrored (det < 0) solution.  A proper rotation cannot map
        a volume whose axis orientation is flipped relative to the other
        acquisition (a common uCT-vs-lightsheet situation); the forced
        det > 0 fit then lands far off with a large RMS.  Compare the RMS
        of both fits to detect that case.

    Returns
    -------
    (transform, rms_um, scale)
        ``scale`` is uCT-size / lightsheet-size: the inverse of the global
        shrinkage the sample underwent during decalcification and clearing.
    """
    fx = np.asarray(pts_fixed_um, float)[:, ::-1]   # -> (x, y, z)
    mv = np.asarray(pts_moving_um, float)[:, ::-1]
    if fx.shape != mv.shape or fx.shape[0] < 4 or fx.shape[1] != 3:
        raise ValueError(
            f"need >= 4 paired 3D landmarks; got {fx.shape} vs {mv.shape}"
        )

    mu_f, mu_m = fx.mean(0), mv.mean(0)
    fc, mc = fx - mu_f, mv - mu_m
    cov = mc.T @ fc / fx.shape[0]
    U, D, Vt = np.linalg.svd(cov)
    S = np.eye(3)
    if not allow_reflection and np.linalg.det(U @ Vt) < 0:
        S[2, 2] = -1.0
    R = U @ S @ Vt
    scale = float((D * np.diag(S)).sum() / (fc ** 2).sum() * fx.shape[0])
    t = mu_m - scale * R @ mu_f

    tx = sitk.AffineTransform(3)
    tx.SetMatrix((scale * R).ravel())
    tx.SetTranslation(t)

    residual = (scale * (R @ fx.T)).T + t - mv
    rms = float(np.sqrt((residual ** 2).sum(axis=1).mean()))
    return tx, rms, scale


# ----------------------------------------------------------------------------
# Bone masks
# ----------------------------------------------------------------------------

def _binary_close_um(
    mask: np.ndarray, radius_um: float, voxel_um: Sequence[float],
) -> np.ndarray:
    """Binary closing with a *radius_um* ball, via distance transforms.

    A dense structuring element costs O(element volume) per voxel, which is
    what froze the mask step at fine working resolutions: a 60 um closing at
    5 um voxels is a 25^3 = 15625-voxel cube, ~1 h on a 700^3 volume.  Two
    EDTs cost the same regardless of radius (seconds), and ``sampling``
    makes the ball correctly anisotropic in physical units -- more accurate
    than the rounded voxel cube it replaces, so thresholds tuned earlier
    shift very slightly.
    """
    from scipy import ndimage

    if not mask.any() or radius_um <= 0:
        return mask
    sampling = tuple(float(v) for v in voxel_um)
    # dilate: everything within radius of the mask
    dilated = ndimage.distance_transform_edt(~mask, sampling=sampling) <= radius_um
    # erode the dilation: everything further than radius from its outside
    return ndimage.distance_transform_edt(dilated, sampling=sampling) > radius_um


def _binary_open_um(
    mask: np.ndarray, radius_um: float, voxel_um: Sequence[float],
) -> np.ndarray:
    """Binary opening with a *radius_um* ball, via distance transforms."""
    from scipy import ndimage

    if not mask.any() or radius_um <= 0:
        return mask
    sampling = tuple(float(v) for v in voxel_um)
    eroded = ndimage.distance_transform_edt(mask, sampling=sampling) > radius_um
    if not eroded.any():
        return eroded
    return ndimage.distance_transform_edt(~eroded, sampling=sampling) <= radius_um


def bone_mask(
    vol: np.ndarray,
    threshold: float | None = None,
    voxel_um: Sequence[float] = (1.0, 1.0, 1.0),
    closing_um: float = 30.0,
    min_size_um3: float = 1e6,
) -> tuple[np.ndarray, float]:
    """Binary bone mask by thresholding plus morphological cleanup.

    Parameters
    ----------
    vol : (Z, Y, X) array
        uCT (mineral) or lightsheet autofluorescence (collagen) volume.
    threshold : float, optional
        Intensity threshold; Otsu when ``None``.
    voxel_um : (dz, dy, dx)
        Used to convert the physical cleanup sizes to voxels.
    closing_um : float
        Structuring-element radius for binary closing (bridges trabecular
        gaps and the marrow speckle).
    min_size_um3 : float
        Connected components smaller than this are dropped.

    Returns
    -------
    (mask, threshold_used)
    """
    from scipy import ndimage
    from skimage.filters import threshold_otsu

    v = vol.astype(np.float32)
    if threshold is None:
        sample = v[v > v.min()]
        threshold = float(threshold_otsu(sample if sample.size else v))
    mask = v > threshold

    mask = _binary_close_um(mask, closing_um, voxel_um)

    min_vox = int(min_size_um3 / float(np.prod(voxel_um)))
    if min_vox > 1:
        labels, n = ndimage.label(mask)
        if n:
            sizes = np.bincount(labels.ravel())
            sizes[0] = 0
            mask = np.isin(labels, np.flatnonzero(sizes >= min_vox))
    return mask, float(threshold)


def specimen_mask(
    vol: np.ndarray,
    threshold: float | None = None,
    voxel_um: Sequence[float] = (1.0, 1.0, 1.0),
    smooth_um: float = 40.0,
    closing_um: float = 60.0,
    fill_holes: bool = True,
) -> tuple[np.ndarray, float]:
    """Binary mask of the whole specimen -- its outline, voids included.

    The counterpart to :func:`bone_mask` for volumes that contain no bone
    signal to threshold.  A decalcified, cleared sample imaged for a specific
    label (vasculature, say) has no mineral and often no collagen contrast:
    bone is simply an unlabelled void inside the tissue.  Masking to "bone"
    there is impossible, but the mask's actual job -- keeping the metric off
    the background -- is still served by the specimen envelope, and the uCT's
    bone maps onto the voids the envelope encloses.  Mattes MI is fine with
    that: it needs a consistent intensity relationship between the two
    volumes, not a matching one, so bone-bright-in-uCT against
    void-in-lightsheet is a relationship it can use.

    The threshold is Otsu on ``log1p`` of a smoothed copy.  Log scale matters:
    on sparsely labelled data a linear Otsu is dragged up to the label itself
    (measured 1.5% of volume on an aSMA jaw stack, versus 40% for the envelope
    it should have found).  Smoothing first merges sparse structures into a
    tissue-density field so the boundary follows the specimen, not the label.

    Parameters
    ----------
    vol : (Z, Y, X) array
        Volume to outline.
    threshold : float, optional
        Intensity threshold on the smoothed volume; automatic when ``None``.
    voxel_um : (dz, dy, dx)
        Converts the physical sizes below to voxels.
    smooth_um : float
        Gaussian sigma applied before thresholding.
    closing_um : float
        Structuring-element radius for binary closing.
    fill_holes : bool
        Fill interior voids, so enclosed bone counts as inside the specimen.
        The point of the mask, but it also swallows genuine cavities.

    Returns
    -------
    (mask, threshold_used)
    """
    from scipy import ndimage
    from skimage.filters import threshold_otsu

    v = vol.astype(np.float32)
    sigma = np.maximum(smooth_um / np.asarray(voxel_um, float), 0.5)
    smooth = ndimage.gaussian_filter(v, sigma)
    if threshold is None:
        threshold = float(np.expm1(threshold_otsu(np.log1p(
            np.clip(smooth - smooth.min(), 0, None)))) + smooth.min())
    mask = smooth > threshold

    mask = _binary_close_um(mask, closing_um, voxel_um)
    labels, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        mask = labels == int(sizes.argmax())
    if fill_holes:
        mask = ndimage.binary_fill_holes(mask)
    return mask, float(threshold)


def tissue_mask(
    vol: np.ndarray,
    threshold: float | None = None,
    voxel_um: Sequence[float] = (1.0, 1.0, 1.0),
    smooth_um: float = 20.0,
) -> tuple[np.ndarray, float]:
    """Voxels carrying real signal -- labelled structures plus dim tissue.

    The positive half of the void derivation (see :func:`void_mask`).
    Thresholding *presence* of signal is robust in a way thresholding
    darkness is not: the ambiguous population is dim tissue, and here it
    falls on the safe side -- dim tissue counted as tissue merely shrinks
    the derived void toward the true bone hole, whereas dim tissue counted
    as void inflates the target and, downstream, the registered bone.

    Parameters
    ----------
    vol : (Z, Y, X) array
        Lightsheet volume.
    threshold : float, optional
        Signal level on the smoothed volume; above it is tissue.  When
        ``None``, triangle threshold on ``log1p`` of the smoothed values
        inside the specimen envelope -- triangle suits the heavily skewed
        histogram of sparse fluorescence, landing at the foot of the
        background peak rather than splitting the tissue population the way
        Otsu does.
    voxel_um : (dz, dy, dx)
        Converts *smooth_um* to voxels.
    smooth_um : float
        Gaussian sigma applied before thresholding, merging sparse labelled
        structures into a tissue-density field.

    Returns
    -------
    (mask, threshold_used)
    """
    from scipy import ndimage

    v = vol.astype(np.float32)
    sigma = np.maximum(smooth_um / np.asarray(voxel_um, float), 0.5)
    smooth = ndimage.gaussian_filter(v, sigma)
    if threshold is None:
        envelope, _ = specimen_mask(vol, voxel_um=voxel_um)
        threshold = _tissue_threshold(smooth, envelope)
    return smooth > threshold, float(threshold)


def _tissue_threshold(smooth: np.ndarray, envelope: np.ndarray) -> float:
    """Automatic tissue-detection level, from the in-envelope histogram.

    Neither classical threshold works alone here.  Otsu splits the *tissue*
    population (94 on the aSMA jaw stack, median tissue 69 -- half the dim
    tissue read as void, the failure that let registration inflate the bone).
    Triangle lands at the foot of the background peak (8.8 on the same data),
    below the residual signal floor of the bone hole itself, so nothing reads
    as void at all.  The log-domain midpoint of the two brackets the hole
    floor from both sides (~29 on that data) and is a usable starting point;
    it remains an estimate, so the threshold is surfaced for tuning and the
    void volume should be sanity-checked against the uCT bone volume.
    """
    from skimage.filters import threshold_otsu, threshold_triangle

    inside = smooth[envelope]
    if inside.size == 0:
        return float("inf")
    base = float(inside.min())
    la = np.log1p(np.clip(inside - base, 0, None))
    log_thr = 0.5 * (threshold_triangle(la) + threshold_otsu(la))
    return float(np.expm1(log_thr) + base)


def void_mask(
    vol: np.ndarray,
    threshold: float | None = None,
    voxel_um: Sequence[float] = (1.0, 1.0, 1.0),
    smooth_um: float = 20.0,
    envelope_threshold: float | None = None,
    interior_um: float = 60.0,
    opening_um: float = 20.0,
    min_size_um3: float = 1e6,
    keep_largest: bool = False,
    full: bool = False,
):
    """The specimen interior not occupied by tissue -- the bone-shaped hole.

    Bone leaves no signal in a decalcified, specifically labelled lightsheet
    volume.  Rather than thresholding *darkness* (fragile: dim tissue and
    void overlap, and an Otsu split lands mid-tissue -- measured 94 against
    a median tissue signal of 69 on the aSMA jaw stack, which handed half
    the dim tissue to the void and let the registration inflate the bone to
    fill it), the void is derived as a complement: segment *tissue* with
    :func:`tissue_mask`, and whatever remains strictly inside the specimen
    envelope is available for bone.  Dark *outside* the specimen is excluded
    by the envelope; the ambiguous dim-tissue population fails safe (see
    :func:`tissue_mask`).

    Pair with :func:`distance_map` and :func:`register`
    (``metric="meansquares"``).

    Parameters
    ----------
    vol : (Z, Y, X) array
        Lightsheet volume.
    threshold : float, optional
        Tissue-detection level on the smoothed volume (above = tissue);
        automatic when ``None``.
    voxel_um : (dz, dy, dx)
        Converts the physical sizes below to voxels.
    smooth_um : float
        Gaussian sigma applied before thresholding.
    envelope_threshold : float, optional
        Passed to :func:`specimen_mask` for the enclosing envelope.
    interior_um : float
        The envelope is eroded by this much before the void is taken, so only
        strictly interior voxels qualify -- the envelope's own smoothing
        leaves a skirt of blurred near-zero background inside its boundary
        that would otherwise read as void (85% of candidate voxels on a
        synthetic test).  Keep it above the combined smoothing scales.
    opening_um : float
        Binary opening radius, removing thin interstitial gaps.
    min_size_um3 : float
        Drop components smaller than this.
    keep_largest : bool
        Keep only the largest component.
    full : bool
        Return a dict with the intermediate masks instead of the tuple.

    Returns
    -------
    (mask, threshold_used) -- or, with ``full=True``, a dict with keys
    ``mask``, ``threshold``, ``tissue`` (at the same threshold, for QC) and
    ``envelope`` (after interior erosion).
    """
    from scipy import ndimage

    v = vol.astype(np.float32)
    envelope, _ = specimen_mask(
        vol, threshold=envelope_threshold, voxel_um=voxel_um)
    if interior_um > 0 and envelope.any():
        envelope = ndimage.distance_transform_edt(
            envelope, sampling=tuple(float(x) for x in voxel_um)) > interior_um
    sigma = np.maximum(smooth_um / np.asarray(voxel_um, float), 0.5)
    smooth = ndimage.gaussian_filter(v, sigma)

    if threshold is None:
        threshold = _tissue_threshold(smooth, envelope)
    tissue = smooth > threshold
    mask = envelope & ~tissue

    mask = _binary_open_um(mask, opening_um, voxel_um)
    labels, n = ndimage.label(mask)
    if n:
        sizes = np.bincount(labels.ravel())
        sizes[0] = 0
        if keep_largest:
            keep = [int(sizes.argmax())]
        else:
            min_vox = int(min_size_um3 / float(np.prod(voxel_um)))
            keep = np.flatnonzero(sizes >= max(min_vox, 1))
        mask = np.isin(labels, keep)
    if full:
        return {"mask": mask, "threshold": float(threshold),
                "tissue": tissue, "envelope": envelope}
    return mask, float(threshold)


def restrict_mask_to_region(
    moving_mask: np.ndarray,
    moving_img: sitk.Image,
    region_fixed: np.ndarray,
    fixed_img: sitk.Image,
    transform: sitk.Transform,
) -> np.ndarray:
    """Keep only the part of *moving_mask* that maps inside a fixed-frame region.

    The shape route's objective assumes every bone voxel has a void
    counterpart.  Bone that cannot have one -- enamel crowns (dissolved by
    decalcification, so they end at the dentin surface in the lightsheet),
    bone outside the lightsheet crop -- contributes pure mismatch, and under
    a rigid model that mismatch is paid by dragging the *whole* body off the
    anatomy: refinement then looks worse than the landmark fit it started
    from.  Restricting the moving mask to the part that lands inside the
    specimen envelope (under the landmark transform) removes exactly those
    voxels from the objective.

    Parameters
    ----------
    moving_mask : (Z, Y, X) bool array
        Mask in the moving (uCT) frame.
    moving_img, fixed_img : sitk.Image
        Geometry carriers for the two frames.
    region_fixed : (Z, Y, X) bool array
        Region in the fixed (lightsheet) frame, e.g. the specimen envelope.
    transform : sitk.Transform
        Fixed-to-moving map (the landmark initialisation).  Must be
        invertible -- similarity/affine transforms are.

    Returns
    -------
    bool array
        ``moving_mask`` with voxels outside the mapped region removed.
    """
    region_img = _mask_to_sitk(region_fixed, fixed_img)
    warped = sitk.Resample(region_img, moving_img, transform.GetInverse(),
                           sitk.sitkNearestNeighbor, 0.0)
    return moving_mask & (sitk.GetArrayFromImage(warped) > 0)


def distance_map(
    mask_zyx: np.ndarray,
    like: sitk.Image,
    clamp_um: float | None = 1000.0,
) -> sitk.Image:
    """Signed distance to a mask surface -- negative inside -- in *like*'s frame.

    Registering two binary masks directly gives an optimizer almost nothing to
    descend: the metric only changes where the two overlaps differ, and is flat
    everywhere else.  Distance maps replace that with a smooth field that
    slopes toward the surface from any starting point, which is what makes
    shape-to-shape registration converge from a rough landmark initialisation.

    Parameters
    ----------
    mask_zyx : (Z, Y, X) bool array
        Mask to convert.
    like : sitk.Image
        Supplies spacing/origin/direction; must match *mask_zyx* in size.
    clamp_um : float or None
        Clamp the distance to +/- this.  Without it, voxels far from the shape
        carry huge values that dominate a least-squares metric and drag the fit
        toward the bounding box rather than the surface.

    Returns
    -------
    sitk.Image
        float32 distance field in micrometres.
    """
    img = _mask_to_sitk(mask_zyx, like)
    dist = sitk.SignedMaurerDistanceMap(
        img, insideIsPositive=False, squaredDistance=False,
        useImageSpacing=True,
    )
    dist = sitk.Cast(dist, sitk.sitkFloat32)
    if clamp_um is not None:
        dist = sitk.Clamp(dist, sitk.sitkFloat32, -float(clamp_um),
                          float(clamp_um))
    return dist


# ----------------------------------------------------------------------------
# Intensity-based registration (affine -> B-spline)
# ----------------------------------------------------------------------------

def _iteration_logger(method: sitk.ImageRegistrationMethod, history: list,
                      log: Callable[[str], None], every: int = 20) -> None:
    """Log the metric every *every* iterations, labelled by pyramid level.

    The optimiser's iteration counter restarts at every resolution level,
    so without the level label the log reads as if the search had started
    over; the transform carries across levels, only the counter resets.
    """
    level = [0]

    def _on_level():
        level[0] += 1
        log(f"  resolution level {level[0]} (iteration counter restarts)")

    def _on_iteration():
        it = method.GetOptimizerIteration()
        val = method.GetMetricValue()
        history.append(val)
        if it % every == 0:
            log(f"    iter {it:4d}  metric {val:.5f}")

    method.AddCommand(sitk.sitkMultiResolutionIterationEvent, _on_level)
    method.AddCommand(sitk.sitkIterationEvent, _on_iteration)


def register(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial: sitk.Transform,
    fixed_mask: np.ndarray | None = None,
    moving_mask: np.ndarray | None = None,
    do_bspline: bool = True,
    grid_um: float = 500.0,
    affine_iterations: int = 300,
    bspline_iterations: int = 80,
    sampling: float = 0.10,
    metric: str = "mi",
    affine_model: str = "affine",
    log: Callable[[str], None] = print,
) -> tuple[sitk.CompositeTransform, dict]:
    """Refine an initial transform with affine and optional B-spline stages.

    Random sampling, multi-resolution pyramid; the metric is restricted to the
    masks when given, which keeps the problem off the background.

    *metric* selects what is being matched.  ``"mi"`` (Mattes mutual
    information) is for intensity volumes and tolerates the modalities
    disagreeing about polarity.  ``"meansquares"`` is for the shape route:
    feed :func:`distance_map` of the uCT bone and of the lightsheet
    :func:`void_mask` as *moving* and *fixed*, and the objective becomes
    "put the bone where the bone is missing".  ``"correlation"`` suits
    same-modality intensity pairs.

    *affine_model* bounds the first stage's freedom: ``"affine"`` (12 DOF),
    ``"similarity"`` (7 DOF: rotation, translation, isotropic scale) or
    ``"rigid"`` (6 DOF).  This matters most for the shape route: least
    squares on distance fields is minimised by making the surfaces coincide,
    so if the fixed shape is drawn too large, a full affine will
    anisotropically inflate the moving shape to fill it -- and a B-spline
    will do so locally.  ``"similarity"`` caps the damage at a global scale
    error, which is also all the physics calls for: decalcification
    shrinkage is approximately isotropic.  ``info["affine_scales"]`` reports
    the fitted stage's singular values; values far from 1 (or from the
    landmark shrinkage) mean the target mask is the wrong size.

    Returns
    -------
    (transform, info)
        ``transform`` maps fixed physical points to moving physical points
        (composite: initial, then affine, then B-spline correction).
        ``info`` holds per-stage metric histories.
    """
    info: dict = {}
    total = sitk.CompositeTransform(3)
    total.AddTransform(initial)

    metrics = {
        "mi": lambda m: m.SetMetricAsMattesMutualInformation(
            numberOfHistogramBins=50),
        "meansquares": lambda m: m.SetMetricAsMeanSquares(),
        "correlation": lambda m: m.SetMetricAsCorrelation(),
    }
    if metric not in metrics:
        raise ValueError(f"unknown metric {metric!r}; "
                         f"expected one of {sorted(metrics)}")

    def _method(shrink, sigmas):
        m = sitk.ImageRegistrationMethod()
        metrics[metric](m)
        m.SetMetricSamplingStrategy(m.RANDOM)
        m.SetMetricSamplingPercentage(sampling, sitk.sitkWallClock)
        if fixed_mask is not None:
            m.SetMetricFixedMask(_mask_to_sitk(fixed_mask, fixed))
        if moving_mask is not None:
            m.SetMetricMovingMask(_mask_to_sitk(moving_mask, moving))
        m.SetInterpolator(sitk.sitkLinear)
        m.SetShrinkFactorsPerLevel(shrink)
        m.SetSmoothingSigmasPerLevel(sigmas)
        m.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
        return m

    # --- affine ------------------------------------------------------------
    models = {
        "affine": sitk.AffineTransform,
        "similarity": sitk.Similarity3DTransform,
        "rigid": sitk.Euler3DTransform,
    }
    if affine_model not in models:
        raise ValueError(f"unknown affine_model {affine_model!r}; "
                         f"expected one of {sorted(models)}")
    stage0 = (sitk.AffineTransform(3) if affine_model == "affine"
              else models[affine_model]())
    stage0.SetCenter(fixed.TransformContinuousIndexToPhysicalPoint(
        [sz / 2.0 for sz in fixed.GetSize()]))

    log(f"{affine_model} stage")
    m = _method([4, 2, 1], [2, 1, 0])
    m.SetOptimizerAsRegularStepGradientDescent(
        learningRate=1.0, minStep=1e-4,
        numberOfIterations=affine_iterations,
        relaxationFactor=0.6, gradientMagnitudeTolerance=1e-6,
    )
    m.SetOptimizerScalesFromPhysicalShift()
    m.SetMovingInitialTransform(total)
    m.SetInitialTransform(stage0, inPlace=False)
    hist: list = []
    _iteration_logger(m, hist, log)
    affine_opt = m.Execute(fixed, moving)
    info["affine_metric"] = hist
    info["affine_stop"] = m.GetOptimizerStopConditionDescription()
    try:
        # Execute wraps the optimised stage in a CompositeTransform
        inner = affine_opt.Downcast()
        while isinstance(inner, sitk.CompositeTransform):
            inner = inner.GetNthTransform(
                inner.GetNumberOfTransforms() - 1).Downcast()
        mat = np.array(inner.GetMatrix()).reshape(3, 3)
        info["affine_scales"] = np.linalg.svd(mat, compute_uv=False).tolist()
        log("  stage scales: "
            + " / ".join(f"{v:.3f}" for v in info["affine_scales"]))
    except Exception:
        logger_note = "  (stage scales unavailable)"
        log(logger_note)
    log(f"  final metric {hist[-1]:.5f}" if hist else "  no iterations ran")
    total.AddTransform(affine_opt)

    # --- B-spline ----------------------------------------------------------
    if do_bspline:
        log(f"B-spline stage (control grid {grid_um:g} um)")
        size = np.array(fixed.GetSize()) * np.array(fixed.GetSpacing())
        mesh = [max(2, int(round(s / grid_um))) for s in size]
        bspline0 = sitk.BSplineTransformInitializer(fixed, mesh)
        m = _method([2, 1], [1, 0])
        m.SetOptimizerAsLBFGSB(
            gradientConvergenceTolerance=1e-7,
            numberOfIterations=bspline_iterations,
            maximumNumberOfCorrections=5,
            maximumNumberOfFunctionEvaluations=2000,
        )
        m.SetMovingInitialTransform(total)
        m.SetInitialTransform(bspline0, inPlace=True)
        hist = []
        _iteration_logger(m, hist, log, every=10)
        bspline_opt = m.Execute(fixed, moving)
        info["bspline_metric"] = hist
        info["bspline_stop"] = m.GetOptimizerStopConditionDescription()
        log(f"  final metric {hist[-1]:.5f}" if hist else "  no iterations ran")
        total.AddTransform(bspline_opt)

    return total, info


def resample_np(
    moving: sitk.Image,
    reference: sitk.Image,
    transform: sitk.Transform,
    default_value: float = 0.0,
) -> np.ndarray:
    """Resample *moving* onto *reference*'s grid; returns (Z, Y, X) float32."""
    out = sitk.Resample(moving, reference, transform, sitk.sitkLinear,
                        default_value, sitk.sitkFloat32)
    return sitk.GetArrayFromImage(out)


# ----------------------------------------------------------------------------
# Local intensity refinement ("wiggle") -- no masks
# ----------------------------------------------------------------------------

def roi_box_mask(
    like: sitk.Image,
    pts_zyx_um: np.ndarray,
    margin_um: float = 300.0,
) -> np.ndarray:
    """Axis-aligned box around *pts_zyx_um* (plus margin) on *like*'s grid.

    Two points give a box; more give their bounding box.  Used to confine a
    local refinement to the anatomy that matters -- the teeth -- so bone
    elsewhere in the field cannot vote.

    Returns
    -------
    (Z, Y, X) bool array
    """
    pts = np.asarray(pts_zyx_um, float).reshape(-1, 3)
    if len(pts) < 1:
        raise ValueError("roi_box_mask needs at least one point")
    lo_um = pts.min(0) - margin_um
    hi_um = pts.max(0) + margin_um
    origin = np.array(like.GetOrigin())[::-1]
    spacing = np.array(like.GetSpacing())[::-1]
    size = np.array(like.GetSize())[::-1]
    lo = np.clip(np.floor((lo_um - origin) / spacing), 0, size).astype(int)
    hi = np.clip(np.ceil((hi_um - origin) / spacing) + 1, 0, size).astype(int)
    mask = np.zeros(tuple(int(v) for v in size), dtype=bool)
    mask[lo[0]:hi[0], lo[1]:hi[1], lo[2]:hi[2]] = True
    return mask


def rigid_parts(t: sitk.Transform) -> dict:
    """Rotation (deg), shift (um), scale and shape change of a stage.

    ``axis_scales`` are the singular values of the matrix (all equal for a
    rigid or similarity stage); ``anisotropy`` is their max/min ratio minus
    one and ``shear_deg`` the largest departure of the axes from
    orthogonality -- both zero unless the stage is affine.
    """
    m = np.array(t.GetMatrix()).reshape(3, 3)
    u, sv, vt = np.linalg.svd(m)
    scale = float(np.cbrt(abs(np.linalg.det(m))))
    r = u @ vt                                   # nearest rotation
    angle = float(np.degrees(np.arccos(np.clip((np.trace(r) - 1) / 2, -1, 1))))
    shift = float(np.linalg.norm(t.GetTranslation()))
    cols = m / np.linalg.norm(m, axis=0)
    cosines = [abs(cols[:, i] @ cols[:, j]) for i in range(3)
               for j in range(i + 1, 3)]
    shear = float(np.degrees(np.arcsin(np.clip(max(cosines), 0, 1))))
    return {"rotation_deg": angle, "shift_um": shift, "scale": scale,
            "axis_scales": sv.tolist(),
            "anisotropy": float(sv.max() / sv.min() - 1.0),
            "shear_deg": shear}


_STAGE_MODELS = {"rigid": sitk.Euler3DTransform,
                 "similarity": sitk.Similarity3DTransform,
                 "affine": sitk.AffineTransform}


def _make_stage(model: str, centre) -> sitk.Transform:
    if model not in _STAGE_MODELS:
        raise ValueError(f"unknown model {model!r}; expected one of "
                         f"{sorted(_STAGE_MODELS)}")
    stage = (sitk.AffineTransform(3) if model == "affine"
             else _STAGE_MODELS[model]())
    stage.SetCenter(centre)
    return stage


def _damp_affine(method: sitk.ImageRegistrationMethod, model: str,
                 stiffness: float) -> None:
    """Make the matrix parameters of an affine stage *stiffness* x harder
    to move than the translation, so shape only changes when the data
    insists -- a "minimal" affine."""
    if model == "affine" and stiffness > 1.0:
        method.SetOptimizerWeights([1.0 / float(stiffness)] * 9 + [1.0] * 3)


def _set_sampling(method: sitk.ImageRegistrationMethod,
                  sampling: float) -> None:
    """Deterministic full sampling at 1.0, random otherwise."""
    if sampling >= 1.0:
        method.SetMetricSamplingStrategy(method.NONE)
    else:
        method.SetMetricSamplingStrategy(method.RANDOM)
        method.SetMetricSamplingPercentage(float(sampling), sitk.sitkWallClock)


def _log_shape_change(info: dict, log: Callable[[str], None]) -> None:
    if info.get("anisotropy", 0.0) > 1e-4 or info.get("shear_deg", 0.0) > 1e-3:
        sc = " / ".join(f"{v:.4f}" for v in info["axis_scales"])
        log(f"  shape change: axis scales {sc}, anisotropy "
            f"{info['anisotropy']:.2%}, shear {info['shear_deg']:.2f} deg"
            + ("  -- above 2%: check the overlay before trusting it"
               if info["anisotropy"] > 0.02 else ""))


def collision_images(
    fixed: sitk.Image,
    moving: sitk.Image,
    roi_mask: np.ndarray,
    gamma: float = 3.0,
    weight: float = 3.0,
    bright_percentile: float = 99.5,
    bright_level: float | None = None,
) -> tuple[sitk.Image, sitk.Image, dict]:
    """Weighted images whose correlation penalises mineral on bright LS.

    Plain anticorrelation weighs every voxel by its intensity deviation, so a
    vessel threading a tooth through a canal -- a few bright LS voxels where
    the uCT is solid mineral -- is outvoted by the bulk.  Here the lightsheet
    is turned into a *cost* ``x + weight * x ** gamma`` of the normalised
    brightness ``x`` (0 at the dark level, 1 at the brightest structures).
    The linear term keeps the ordinary attraction of mineral to dark voids --
    without it the objective is pure repulsion and the optimiser walks away
    (measured: 35 um start -> 95 um with a pure power law) -- and the power
    term makes the brightest structures (vessels) cost several times more
    than tissue.  The uCT keeps only its positive part above soft tissue.
    Maximising the correlation of ``-cost`` with the mineral then means: put
    mineral where the cost is lowest, and above all keep it off the vessels.

    Percentiles are taken inside *roi_mask* (fixed frame) for the lightsheet
    (5th = dark level, *bright_percentile* = the level that saturates the
    cost) and over the whole uCT for the mineral level.  *bright_percentile*
    must sit on the vessels, not on tissue: if the ROI holds much bright
    tissue, 99.5 lands in the tissue, most of it then costs the full
    ``1 + weight`` and gamma/weight only rescale the cost -- which a
    correlation ignores.  Push it up (99.9, 99.99) until the returned
    ``ls_bright`` level is a vessel intensity -- or give the vessel
    intensity directly as *bright_level*, which overrides the percentile.

    Returns
    -------
    (fixed_cost_neg, moving_mineral, levels)
        ``levels`` holds the intensity levels used, for reporting.
    """
    ls = sitk.GetArrayFromImage(fixed).astype(np.float32)
    roi = np.asarray(roi_mask, bool)
    inside = ls[roi]
    bg, hi = np.percentile(inside, [5.0, float(bright_percentile)])
    if bright_level is not None:
        hi = float(bright_level)
    hi = max(hi, bg + 1e-6)
    # Saturate at the bright level: every vessel voxel costs the same
    # ``1 + weight`` instead of an outlier value that swamps the correlation.
    x = np.clip((ls - bg) / (hi - bg), 0.0, 1.0)
    cost = x + float(weight) * x ** float(gamma)
    f = sitk.GetImageFromArray(-cost.astype(np.float32))
    f.CopyInformation(fixed)

    ct = sitk.GetArrayFromImage(moving).astype(np.float32)
    soft = float(np.percentile(ct, 50.0))
    top = float(np.percentile(ct, 99.5))
    mineral = np.clip((ct - soft) / max(top - soft, 1e-6), 0.0, 1.0)
    m = sitk.GetImageFromArray(mineral.astype(np.float32))
    m.CopyInformation(moving)
    return f, m, {"ls_background": float(bg), "ls_bright": float(hi),
                  "ct_soft": soft, "ct_mineral": top}


def collision_fraction(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform: sitk.Transform,
    roi_mask: np.ndarray,
    ls_percentile: float = 99.0,
    ct_threshold: float | None = None,
    ls_threshold: float | None = None,
) -> dict:
    """How much uCT mineral lands on bright lightsheet voxels inside the ROI.

    The number the wiggle is judged by: mineral voxels (uCT above
    *ct_threshold*, Otsu when ``None``) resampled through *transform* onto
    the lightsheet grid, intersected with bright lightsheet voxels (above the
    *ls_percentile* of the ROI).  ``fraction`` is that overlap over all
    mineral voxels in the ROI; ``count`` the overlapping voxel count.
    """
    from skimage.filters import threshold_otsu

    roi = np.asarray(roi_mask, bool)
    ls = sitk.GetArrayFromImage(fixed).astype(np.float32)
    ct_on_ls = resample_np(moving, fixed, transform)
    if ct_threshold is None:
        ct = sitk.GetArrayFromImage(moving)
        sample = ct[ct > np.percentile(ct, 50.0)]
        ct_threshold = float(threshold_otsu(sample)) if sample.size else 0.0
    ls_thr = (float(ls_threshold) if ls_threshold is not None
              else float(np.percentile(ls[roi], ls_percentile)))
    mineral = (ct_on_ls > ct_threshold) & roi
    bright = ls > ls_thr
    hit = int(np.count_nonzero(mineral & bright))
    n = int(np.count_nonzero(mineral))
    return {"fraction": hit / n if n else 0.0, "count": hit, "mineral": n,
            "ls_threshold": ls_thr, "ct_threshold": float(ct_threshold)}


def refine_local(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial: sitk.Transform,
    roi_mask: np.ndarray,
    model: str = "rigid",
    metric: str = "anticorrelation",
    iterations: int = 200,
    max_step_um: float = 5.0,
    min_step_um: float = 0.05,
    relaxation: float = 0.8,
    sampling: float = 1.0,
    shrink: Sequence[int] = (2, 1),
    gamma: float = 3.0,
    weight: float = 3.0,
    bright_percentile: float = 99.5,
    bright_level: float | None = None,
    affine_stiffness: float = 10.0,
    log: Callable[[str], None] = print,
) -> tuple[sitk.AffineTransform, dict]:
    """Small intensity-driven correction of *initial* inside *roi_mask*.

    For the case where a landmark fit is already close and neither modality
    can be segmented reliably: mineral is bright in the uCT exactly where the
    decalcified lightsheet is dark, so the two images are *anticorrelated*
    inside bone and teeth.  ``metric="anticorrelation"`` negates the fixed
    (lightsheet) image and maximises normalised cross-correlation with the
    uCT; no threshold, no mask beyond the region of interest.  ``"mi"`` uses
    Mattes mutual information instead, which is polarity-agnostic but weaker
    on sparse data.  ``"collision"`` is anticorrelation on the weighted
    images of :func:`collision_images`: the lightsheet becomes a cost rising
    as ``brightness ** gamma``, so mineral overlapping a bright vessel is
    penalised far more than mineral on dim tissue -- the objective for
    threading vessels through canals in the teeth.

    The search is deliberately confined: *model* is ``"rigid"`` (6 DOF),
    ``"similarity"`` (7 DOF) or a *minimal* ``"affine"`` (12 DOF whose nine
    matrix parameters are damped by *affine_stiffness* relative to the
    translation, so shape changes only when the data insists; the fitted
    axis scales and shear are reported), the optimiser's largest step is
    *max_step_um*
    (the physical step scaling makes the learning rate a distance), and only
    voxels inside *roi_mask* (fixed frame) contribute.  The correction is
    composed onto *initial* and returned as one affine, with its magnitude in
    ``info`` so a "few um of wiggle" can be verified as exactly that.

    Parameters
    ----------
    fixed, moving : sitk.Image
        Lightsheet and uCT images in micrometre geometry.
    initial : sitk.Transform
        Fixed-to-moving transform to refine (the landmark fit).
    roi_mask : (Z, Y, X) bool array
        Region on *fixed*'s grid where the metric is evaluated; see
        :func:`roi_box_mask`.
    model : {"rigid", "similarity", "affine"}
    metric : {"correlation", "anticorrelation", "mi", "collision"}
        ``"correlation"`` is the same-polarity case: both datasets show the
        same structures bright (two rounds of one stain, two channels of one
        acquisition).
    iterations : int
    max_step_um, min_step_um : float
        Largest and smallest optimiser step, in micrometres of physical
        shift.  The step shrinks by *relaxation* each time the gradient
        direction flips and the search stops below *min_step_um*, so this
        pair sets how long the wiggle keeps refining.
    relaxation : float
        Step multiplier on a direction flip (0.8: ten flips take 5 um to
        0.5 um; the old 0.5 collapsed in three).
    sampling : float
        Fraction of ROI voxels sampled per iteration.  ``1.0`` (default)
        evaluates every voxel deterministically -- the ROI is small, and a
        random subset gives a noisy gradient whose sign flips on every
        iteration, which is what collapses the step early.
    shrink : sequence of int
        Multi-resolution shrink factors, coarse to fine.
    gamma, weight, bright_percentile : float
        Vessel-penalty exponent, weight and the LS percentile that defines
        "vessel-bright" for ``metric="collision"``; see
        :func:`collision_images`.
    bright_level : float, optional
        Vessel intensity in LS units; overrides *bright_percentile*.
    affine_stiffness : float
        For ``model="affine"``: how much harder the matrix parameters are
        to move than the translation (1 = unconstrained affine).

    Returns
    -------
    (transform, info)
        ``transform`` is a single :class:`sitk.AffineTransform`
        (``initial`` then the correction).  ``info`` carries the metric
        history, the stop condition and the correction's
        ``rotation_deg`` / ``shift_um`` / ``scale``.
    """
    if metric not in ("correlation", "anticorrelation", "mi", "collision"):
        raise ValueError(f"unknown metric {metric!r}; expected "
                         f"'correlation', 'anticorrelation', 'mi' or "
                         f"'collision'")
    roi = np.asarray(roi_mask, bool)
    if not roi.any():
        raise ValueError("roi_mask is empty")

    fixed_used, moving_used = fixed, moving
    levels: dict = {}
    if metric == "anticorrelation":
        fixed_used = sitk.Cast(fixed, sitk.sitkFloat32) * -1.0
    elif metric == "correlation":
        fixed_used = sitk.Cast(fixed, sitk.sitkFloat32)
    elif metric == "collision":
        fixed_used, moving_used, levels = collision_images(
            fixed, moving, roi, gamma=gamma, weight=weight,
            bright_percentile=bright_percentile, bright_level=bright_level)
        src = ("given" if bright_level is not None
               else f"p{bright_percentile:g} of ROI")
        log(f"  collision levels: LS dark {levels['ls_background']:.0f}, "
            f"vessel-bright {levels['ls_bright']:.0f} ({src}); uCT soft "
            f"{levels['ct_soft']:.0f}, mineral {levels['ct_mineral']:.0f}")

    # Centre the stage on the ROI so the translation parameter is the shift
    # of the anatomy in question, not of some distant corner.
    idx = np.argwhere(roi).mean(0)[::-1]
    centre = fixed.TransformContinuousIndexToPhysicalPoint(
        [float(v) for v in idx])
    stage = _make_stage(model, centre)

    m = sitk.ImageRegistrationMethod()
    if metric == "mi":
        m.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    else:
        m.SetMetricAsCorrelation()
    _set_sampling(m, sampling)
    m.SetMetricFixedMask(_mask_to_sitk(roi, fixed))
    m.SetInterpolator(sitk.sitkLinear)
    shrink = [int(v) for v in shrink]
    m.SetShrinkFactorsPerLevel(shrink)
    m.SetSmoothingSigmasPerLevel([max(v // 2, 0) for v in shrink])
    m.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    m.SetOptimizerAsRegularStepGradientDescent(
        learningRate=float(max_step_um), minStep=float(min_step_um),
        numberOfIterations=int(iterations),
        relaxationFactor=float(relaxation),
        gradientMagnitudeTolerance=1e-6)
    m.SetOptimizerScalesFromPhysicalShift()
    _damp_affine(m, model, affine_stiffness)
    m.SetMovingInitialTransform(initial)
    m.SetInitialTransform(stage, inPlace=True)
    hist: list = []
    _iteration_logger(m, hist, log)
    m.Execute(fixed_used, moving_used)

    info = {"metric": hist, "stop": m.GetOptimizerStopConditionDescription(),
            "levels": levels}
    info.update(rigid_parts(stage))
    log(f"  correction: {info['rotation_deg']:.3f} deg, "
        f"{info['shift_um']:.1f} um shift, scale {info['scale']:.4f}"
        f"  ({len(hist)} iterations)")
    _log_shape_change(info, log)
    total = compose_affine(initial, stage)
    return total, info


def aligned_bone_mask(
    fixed: sitk.Image,
    moving: sitk.Image,
    transform: sitk.Transform,
    threshold: float | None = None,
) -> tuple[np.ndarray, np.ndarray, float]:
    """Mineral mask of the uCT *as already aligned* onto the lightsheet grid.

    The uCT is resampled through *transform* onto *fixed*'s grid and
    thresholded there (Otsu over the values above the median when
    *threshold* is ``None``).  No morphological closing: canals must stay
    open, or a closed canal would count as mineral and be pushed off the
    very vessel it should enclose.  Thresholding the aligned image rather
    than the native uCT keeps mask, overlay and ROI in one frame, so the
    mask you check in napari is exactly the one that votes.

    Returns
    -------
    (aligned, mask, threshold)
        The resampled uCT (float32, lightsheet grid), the boolean mask and
        the threshold used.
    """
    from skimage.filters import threshold_otsu

    aligned = resample_np(moving, fixed, transform)
    if threshold is None:
        sample = aligned[aligned > np.percentile(aligned, 50.0)]
        threshold = float(threshold_otsu(sample)) if sample.size else 0.0
    return aligned, aligned > float(threshold), float(threshold)


def refine_local_bone(
    fixed: sitk.Image,
    moving: sitk.Image,
    initial: sitk.Transform,
    roi_mask: np.ndarray,
    bone_mask: np.ndarray,
    model: str = "rigid",
    iterations: int = 200,
    max_step_um: float = 5.0,
    min_step_um: float = 0.05,
    relaxation: float = 0.8,
    sampling: float = 1.0,
    shrink: Sequence[int] = (2, 1),
    gamma: float = 3.0,
    weight: float = 3.0,
    bright_percentile: float = 99.5,
    bright_level: float | None = None,
    affine_stiffness: float = 10.0,
    log: Callable[[str], None] = print,
) -> tuple[sitk.AffineTransform, dict]:
    """Wiggle so that every uCT mineral voxel sits on the darkest lightsheet.

    The masked variant of :func:`refine_local`.  With a bone mask the
    objective can be stated per voxel: each mineral voxel pays the lightsheet
    cost (:func:`collision_images`: ~0 in a void, ``1 + weight`` on a
    vessel) at the position it lands on, and nothing else votes -- uCT soft
    tissue, air and the specimen outline drop out entirely.  The metric is
    the mean squared cost over the mineral voxels inside the ROI.

    Everything happens in the lightsheet frame: *bone_mask* is the mineral
    of the uCT *already aligned* by *initial* (:func:`aligned_bone_mask`),
    and the search is for a small correction ``S`` of those aligned mineral
    positions.  ITK differentiates a metric through the moving image only,
    so the mask sits on the fixed side (a zero image on the lightsheet grid
    with the mask as sampling mask) and the lightsheet cost is the moving
    image.  A mineral voxel at aligned position ``x`` belongs at ``S(x)``,
    hence the returned lightsheet-to-uCT transform is
    ``initial(S^-1(y))``.

    Parameters
    ----------
    fixed, moving : sitk.Image
        Lightsheet and uCT images in micrometre geometry.
    initial : sitk.Transform
        Lightsheet-to-uCT transform to refine (landmark fit or a previous
        wiggle).
    roi_mask : (Z, Y, X) bool array
        Region on the lightsheet grid; only mineral inside it counts.
    bone_mask : (Z, Y, X) bool array
        Mineral voxels on the lightsheet grid, from the uCT aligned with
        *initial* -- see :func:`aligned_bone_mask`.
    model, iterations, max_step_um, sampling, shrink, gamma, weight,
    bright_percentile, bright_level, affine_stiffness
        As in :func:`refine_local`.

    Returns
    -------
    (transform, info)
        As in :func:`refine_local`; ``info["mineral_voxels"]`` is the number
        of mask voxels that took part.
    """
    roi = np.asarray(roi_mask, bool)
    bone = np.asarray(bone_mask, bool)
    if bone.shape != roi.shape:
        raise ValueError(f"bone_mask {bone.shape} must be on the lightsheet "
                         f"grid {roi.shape} (use aligned_bone_mask)")
    if not roi.any():
        raise ValueError("roi_mask is empty")

    cost_neg, _, levels = collision_images(
        fixed, moving, roi, gamma=gamma, weight=weight,
        bright_percentile=bright_percentile, bright_level=bright_level)
    cost_arr = -sitk.GetArrayFromImage(cost_neg)
    # Outside the ROI the cost is irrelevant; zero it so the ROI edge does
    # not act as a wall (the sampling mask already confines the samples).
    cost_arr[~roi] = 0.0
    cost = sitk.GetImageFromArray(cost_arr.astype(np.float32))
    cost.CopyInformation(fixed)
    zero = sitk.Image(fixed.GetSize(), sitk.sitkFloat32)
    zero.CopyInformation(fixed)

    sample = bone & roi
    n = int(np.count_nonzero(sample))
    if n == 0:
        raise ValueError("no mineral voxels inside the ROI")
    src = ("given" if bright_level is not None
           else f"p{bright_percentile:g} of ROI")
    log(f"  collision levels: LS dark {levels['ls_background']:.0f}, "
        f"vessel-bright {levels['ls_bright']:.0f} ({src}); "
        f"{n} mineral voxels in ROI")

    idx = np.argwhere(sample).mean(0)[::-1]
    centre = fixed.TransformContinuousIndexToPhysicalPoint(
        [float(v) for v in idx])
    stage = _make_stage(model, centre)

    m = sitk.ImageRegistrationMethod()
    m.SetMetricAsMeanSquares()
    _set_sampling(m, sampling)
    m.SetMetricFixedMask(_mask_to_sitk(sample, fixed))
    m.SetInterpolator(sitk.sitkLinear)
    shrink = [int(v) for v in shrink]
    m.SetShrinkFactorsPerLevel(shrink)
    m.SetSmoothingSigmasPerLevel([max(v // 2, 0) for v in shrink])
    m.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    m.SetOptimizerAsRegularStepGradientDescent(
        learningRate=float(max_step_um), minStep=float(min_step_um),
        numberOfIterations=int(iterations),
        relaxationFactor=float(relaxation),
        gradientMagnitudeTolerance=1e-6)
    m.SetOptimizerScalesFromPhysicalShift()
    _damp_affine(m, model, affine_stiffness)
    m.SetInitialTransform(stage, inPlace=True)
    hist: list = []
    _iteration_logger(m, hist, log)
    m.Execute(zero, cost)

    info = {"metric": hist, "stop": m.GetOptimizerStopConditionDescription(),
            "levels": levels, "mineral_voxels": n}
    info.update(rigid_parts(stage))
    log(f"  correction: {info['rotation_deg']:.3f} deg, "
        f"{info['shift_um']:.1f} um shift, scale {info['scale']:.4f}"
        f"  ({len(hist)} iterations)")
    _log_shape_change(info, log)

    # S maps aligned-mineral positions to where they belong; the new
    # lightsheet-to-uCT transform is initial o S^-1.
    s_aff = sitk.AffineTransform(3)
    s_aff.SetCenter(stage.GetCenter())
    s_aff.SetMatrix(stage.GetMatrix())
    s_aff.SetTranslation(stage.GetTranslation())
    s_inv = sitk.AffineTransform(s_aff.GetInverse())
    total = compose_affine(initial, s_inv)
    return total, info


# ----------------------------------------------------------------------------
# Validation
# ----------------------------------------------------------------------------

def read_block(
    path: str | Path, level: int, channel: int,
    lo_idx: Sequence[int], hi_idx: Sequence[int],
    voxel_scale: Sequence[float] | None = None,
) -> tuple[np.ndarray, tuple[float, float, float], tuple[float, float, float]]:
    """Read one sub-block ``[lo:hi]`` (z, y, x indices) of a pyramid level.

    Returns ``(block, voxel_um, origin_um)`` with the origin of the block's
    first voxel in the level-0 anchored frame (see module docstring), the
    optional *voxel_scale* ratios applied.  Indices are clipped to the
    level's logical size; an empty block returns a zero-size array.
    """
    info = next(d for d in list_levels(path, channel) if d["level"] == level)
    shape = np.array(info["shape_zyx"])
    lo = np.clip(np.asarray(lo_idx, int), 0, shape)
    hi = np.clip(np.asarray(hi_idx, int), 0, shape)
    voxel = np.array(info["voxel_um"], float)
    origin = np.array(info["origin_um"], float)
    if voxel_scale is not None:
        r = np.asarray(voxel_scale, float)
        voxel, origin = voxel * r, origin * r
    if (hi <= lo).any():
        block = np.zeros((0, 0, 0), np.float32)
    else:
        with h5py.File(str(path), "r") as f:
            block = f[_data_path(level, channel)][lo[0]:hi[0], lo[1]:hi[1],
                                                  lo[2]:hi[2]]
    return block, tuple(voxel), tuple(origin + lo * voxel)


def full_res_patch(
    ref_path: str | Path, ref_channel: int,
    mov_path: str | Path, mov_channel: int,
    transform: sitk.Transform,
    centre_um: Sequence[float],
    size_um: Sequence[float],
    ref_voxel_scale: Sequence[float] | None = None,
    mov_voxel_scale: Sequence[float] | None = None,
    mov_level: int = 0,
    mov_value_offset: float = 0.0,
) -> dict | None:
    """Reference and transformed-moving data of one box at full resolution.

    The box is ``centre_um +- size_um / 2`` (z, y, x) on the reference's
    level-0 grid.  Only the needed blocks are read: the reference block
    directly, the moving block from the bounding box of the box's corners
    mapped through *transform* (plus a margin), then resampled onto the
    reference block's grid exactly as the fusion does.

    Returns
    -------
    dict or None
        ``ref`` and ``mov`` (float32, same shape), ``voxel`` and ``origin``
        of the block (z, y, x um), ``centre`` and ``partial`` (True when
        part of the box maps outside the moving data and is zero-padded);
        ``None`` when the box lies outside the reference or the moving data.
    """
    centre = np.asarray(centre_um, float)
    half = np.asarray(size_um, float) / 2.0
    g = read_geometry(ref_path)
    voxel0 = np.array(g.voxel_um, float)
    if ref_voxel_scale is not None:
        voxel0 = voxel0 * np.asarray(ref_voxel_scale, float)
    lo = np.floor((centre - half) / voxel0).astype(int)
    hi = np.ceil((centre + half) / voxel0).astype(int) + 1
    ref_block, ref_voxel, ref_origin = read_block(
        ref_path, 0, ref_channel, lo, hi, voxel_scale=ref_voxel_scale)
    if ref_block.size == 0:
        return None
    ref_img = to_sitk(ref_block, ref_voxel, ref_origin)

    # moving-space bounding box of the reference block's corners
    size = np.array(ref_img.GetSize())[::-1]
    corners_um = [np.array(ref_origin) + np.array(c) * (size - 1) * np.array(ref_voxel)
                  for c in np.array(np.meshgrid([0, 1], [0, 1], [0, 1])).reshape(3, -1).T]
    mapped = np.array([np.array(transform.TransformPoint(tuple(p[::-1])))[::-1]
                       for p in corners_um])
    info = next(d for d in list_levels(mov_path, mov_channel) if d["level"] == mov_level)
    mvox = np.array(info["voxel_um"], float)
    morg = np.array(info["origin_um"], float)
    if mov_voxel_scale is not None:
        r = np.asarray(mov_voxel_scale, float)
        mvox, morg = mvox * r, morg * r
    # linear interpolation returns the default value beyond the last voxel
    # centre: a box whose corners map outside that range is zero-padded
    # there, and a residual fit would lock onto the artificial edge
    mshape = np.array(info["shape_zyx"])
    partial = bool(((mapped < morg).any()
                    or (mapped > morg + (mshape - 1) * mvox).any()))
    mlo = np.floor((mapped.min(0) - morg) / mvox).astype(int) - 2
    mhi = np.ceil((mapped.max(0) - morg) / mvox).astype(int) + 3
    mov_block, mov_voxel, mov_origin = read_block(
        mov_path, mov_level, mov_channel, mlo, mhi, voxel_scale=mov_voxel_scale)
    if mov_block.size == 0:
        return None
    mov_block = mov_block.astype(np.float32)
    if mov_value_offset:
        mov_block -= float(mov_value_offset)
    mov_img = to_sitk(mov_block, mov_voxel, mov_origin)
    warped = resample_np(mov_img, ref_img, transform)
    return {"ref": ref_block.astype(np.float32), "mov": warped,
            "voxel": tuple(float(v) for v in ref_voxel),
            "origin": tuple(float(v) for v in ref_origin),
            "centre": tuple(float(v) for v in centre), "partial": partial}


def residual_shift(
    ref_block: np.ndarray, mov_block: np.ndarray,
    voxel_um: Sequence[float],
    max_step_um: float = 2.0,
    iterations: int = 150,
    metric: str = "mi",
    max_shift_um: float | None = None,
) -> dict:
    """Translation left between two co-gridded blocks, by registration.

    *mov_block* is the moving data already resampled through the transform
    under test.  A translation-only fit (mutual information by default, so
    different stains work; ``"correlation"`` for same-modality data) gives
    the displacement still missing: the corrected reference-to-moving map
    is ``transform o T`` (:func:`compose_affine`), and ``|shift|`` is the
    residual in micrometres -- zero for a perfect alignment.

    A per-box fit can run away on weak or ambiguous content (a specimen
    edge, a box with one stain only): *max_shift_um* (default: a quarter
    of the smallest box edge) marks such a result ``reliable=False``.  The
    insets in napari remain the arbiter; the number is a pointer.

    Returns
    -------
    dict
        ``shift_um`` (z, y, x), ``magnitude_um``, ``metric_before``,
        ``metric_after``, ``gain`` (metric improvement), ``reliable``,
        ``stop``.
    """
    if max_shift_um is None:
        extent = np.array(ref_block.shape) * np.asarray(voxel_um, float)
        max_shift_um = float(extent.min()) / 4.0
    fixed = to_sitk(ref_block, voxel_um)
    moving = to_sitk(mov_block, voxel_um)
    m = sitk.ImageRegistrationMethod()
    if metric == "mi":
        m.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
    else:
        m.SetMetricAsCorrelation()
    m.SetMetricSamplingStrategy(m.NONE)
    m.SetInterpolator(sitk.sitkLinear)
    m.SetShrinkFactorsPerLevel([2, 1])
    m.SetSmoothingSigmasPerLevel([1, 0])
    m.SmoothingSigmasAreSpecifiedInPhysicalUnitsOff()
    m.SetOptimizerAsRegularStepGradientDescent(
        learningRate=float(max_step_um), minStep=0.02,
        numberOfIterations=int(iterations), relaxationFactor=0.7,
        gradientMagnitudeTolerance=1e-7)
    m.SetOptimizerScalesFromPhysicalShift()
    t = sitk.TranslationTransform(3)
    m.SetInitialTransform(t, inPlace=True)
    before = m.MetricEvaluate(fixed, moving)
    m.Execute(fixed, moving)
    after = m.MetricEvaluate(fixed, moving)
    shift = np.array(t.GetOffset())[::-1]
    magnitude = float(np.linalg.norm(shift))
    gain = float(before - after)
    return {"shift_um": tuple(float(v) for v in shift),
            "magnitude_um": magnitude,
            "metric_before": float(before), "metric_after": float(after),
            "gain": gain,
            "reliable": bool(magnitude <= max_shift_um and gain >= 0.0),
            "max_shift_um": float(max_shift_um),
            "stop": m.GetOptimizerStopConditionDescription(),
            "transform": t}


def landmark_error_um(
    transform: sitk.Transform,
    pts_fixed_um: np.ndarray,
    pts_moving_um: np.ndarray,
) -> np.ndarray:
    """Per-pair distance (um) between transformed fixed and moving landmarks."""
    fx = np.asarray(pts_fixed_um, float)[:, ::-1]
    mv = np.asarray(pts_moving_um, float)[:, ::-1]
    errs = [np.linalg.norm(np.array(transform.TransformPoint(tuple(p))) - q)
            for p, q in zip(fx, mv)]
    return np.array(errs)


def checkerboard(
    a: np.ndarray, b: np.ndarray, tiles: int = 6, normalize: bool = True,
) -> np.ndarray:
    """3D checkerboard of two same-shape volumes for visual registration QC."""
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")

    def _norm(v):
        v = v.astype(np.float32)
        lo, hi = np.percentile(v, [1.0, 99.5])
        return np.clip((v - lo) / max(hi - lo, 1e-6), 0, 1)

    if normalize:
        a, b = _norm(a), _norm(b)
    idx = [(np.arange(s) // max(1, s // tiles)) % 2 for s in a.shape]
    parity = (idx[0][:, None, None] + idx[1][None, :, None]
              + idx[2][None, None, :]) % 2
    return np.where(parity == 0, a, b)


# ----------------------------------------------------------------------------
# Persistence
# ----------------------------------------------------------------------------

def save_state(
    prefix: str | Path,
    transform: sitk.Transform,
    pts_fixed_um: np.ndarray,
    pts_moving_um: np.ndarray,
    meta: dict | None = None,
) -> tuple[Path, Path]:
    """Write ``<prefix>.tfm`` (transform) and ``<prefix>_landmarks.npz``.

    *meta* entries (arrays/scalars) are stored in the npz under ``meta_*``
    keys -- used to record the voxel-scale ratios the transform's frame
    depends on, so a later session can detect a mismatch.
    """
    prefix = Path(prefix)
    tfm = prefix.with_suffix(".tfm")
    sitk.WriteTransform(transform, str(tfm))
    npz = prefix.parent / f"{prefix.stem}_landmarks.npz"
    extras = {f"meta_{k}": np.asarray(v) for k, v in (meta or {}).items()}
    np.savez(npz, pts_fixed_um=np.asarray(pts_fixed_um),
             pts_moving_um=np.asarray(pts_moving_um), **extras)
    return tfm, npz


def load_meta(prefix: str | Path) -> dict:
    """``meta`` entries stored alongside the landmarks (empty if none)."""
    prefix = Path(prefix)
    npz = prefix.parent / f"{prefix.stem}_landmarks.npz"
    if not npz.exists():
        return {}
    d = np.load(npz)
    return {k[5:]: d[k] for k in d.files if k.startswith("meta_")}


def load_state(prefix: str | Path) -> tuple[sitk.Transform, np.ndarray, np.ndarray]:
    """Inverse of :func:`save_state`."""
    prefix = Path(prefix)
    transform = read_transform(prefix.with_suffix(".tfm"))
    d = np.load(prefix.parent / f"{prefix.stem}_landmarks.npz")
    return transform, d["pts_fixed_um"], d["pts_moving_um"]


def read_transform(path: str | Path) -> sitk.Transform:
    """``sitk.ReadTransform`` downcast to its concrete type when possible."""
    transform = sitk.ReadTransform(str(path))
    try:
        # concrete type (AffineTransform, ...) so callers can compose/invert
        transform = transform.Downcast()
    except Exception:
        pass
    return transform


# ----------------------------------------------------------------------------
# Named-transform registry
# ----------------------------------------------------------------------------
#
# One folder per reference file, ``<ref stem>_registration/`` -- next to the
# file by default, or inside *root* (the notebook's results folder) when
# given.  Each stored transform is three files sharing a name: ``<name>.tfm`` (the
# SimpleITK transform), ``<name>.npz`` (landmark pairs) and ``<name>.json``
# (everything a later session needs to apply it correctly: which file and
# channel it was fitted on, the voxel-scale ratios its frame depends on, and
# the log of how it was obtained).

def registry_dir(ref_path: str | Path, root: str | Path | None = None) -> Path:
    """Folder holding the transforms fitted onto *ref_path*.

    Next to the reference file by default; under *root* when given.
    """
    ref_path = Path(ref_path)
    base = Path(root) if root is not None else ref_path.parent
    return base / f"{ref_path.stem}_registration"


def safe_name(name: str) -> str:
    """File-system safe version of a transform name."""
    name = name.strip().replace("->", " to ")
    name = re.sub(r"[^A-Za-z0-9._ -]+", "_", name)
    name = re.sub(r"\s+", " ", name).strip(" ._")
    return name or "transform"


def default_transform_name(
    moving_path: str | Path, moving_channel: int, moving_channel_name: str = "",
    ref_channel: int = 0, ref_channel_name: str = "",
) -> str:
    """``<moving stem> ch<N> <name> to ch<M> <name>``: unambiguous and readable."""
    def _ch(i, n):
        return f"ch{i}" + (f" {n}" if n else "")
    stem = Path(moving_path).stem
    return safe_name(f"{stem} {_ch(moving_channel, moving_channel_name)}"
                     f" to {_ch(ref_channel, ref_channel_name)}")


def save_transform(
    ref_path: str | Path,
    name: str,
    transform: sitk.Transform,
    meta: dict,
    pts_fixed_um: np.ndarray | None = None,
    pts_moving_um: np.ndarray | None = None,
    root: str | Path | None = None,
) -> dict:
    """Store *transform* under *name* in the registry of *ref_path*.

    Parameters
    ----------
    ref_path : path
        Reference file; the registry folder sits next to it, or under
        *root* when given (see :func:`registry_dir`).
    name : str
        Registry key (sanitised with :func:`safe_name`); an existing entry
        of the same name is overwritten.
    transform : sitk.Transform
        Reference-to-moving map in the (voxel-ratio corrected) frames.
    meta : dict
        JSON-serialisable description.  The notebook records
        ``moving_path``, ``moving_channel``, ``ref_channel``,
        ``ref_voxel_ratio``, ``moving_voxel_ratio``, ``moving_value_offset``
        and ``log``.  ``name``, ``created`` and ``kind`` are added here.
    pts_fixed_um, pts_moving_um : (N, 3) arrays, optional
        Landmark pairs (z, y, x um) the transform was fitted on.

    Returns
    -------
    dict
        The stored metadata (as :func:`list_transforms` reports it).
    """
    folder = registry_dir(ref_path, root)
    folder.mkdir(parents=True, exist_ok=True)
    name = safe_name(name)
    sitk.WriteTransform(transform, str(folder / f"{name}.tfm"))
    fx = np.asarray(pts_fixed_um if pts_fixed_um is not None else np.empty((0, 3)),
                    float)
    mv = np.asarray(pts_moving_um if pts_moving_um is not None else np.empty((0, 3)),
                    float)
    np.savez(folder / f"{name}.npz", pts_fixed_um=fx, pts_moving_um=mv)
    record = dict(meta)
    record.update(
        name=name,
        created=time.strftime("%Y-%m-%d %H:%M:%S"),
        n_landmarks=int(len(fx)),
        summary=_json_safe(transform_summary(transform)),
    )
    record = _json_safe(record)
    (folder / f"{name}.json").write_text(json.dumps(record, indent=2),
                                         encoding="utf-8")
    return record


def _json_safe(value):
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer, np.bool_)):
        return value.item()
    return value


def list_transforms(ref_path: str | Path,
                    root: str | Path | None = None) -> list[dict]:
    """Metadata of every transform stored for *ref_path*, oldest first."""
    folder = registry_dir(ref_path, root)
    if not folder.is_dir():
        return []
    out = []
    for js in sorted(folder.glob("*.json")):
        if not js.with_suffix(".tfm").exists():
            continue
        try:
            rec = json.loads(js.read_text(encoding="utf-8"))
        except Exception:
            continue
        rec.setdefault("name", js.stem)
        out.append(rec)
    out.sort(key=lambda r: r.get("created", ""))
    return out


def load_transform(
    ref_path: str | Path, name: str, root: str | Path | None = None,
) -> tuple[sitk.Transform, np.ndarray, np.ndarray, dict]:
    """Inverse of :func:`save_transform`.

    Returns
    -------
    (transform, pts_fixed_um, pts_moving_um, meta)
    """
    folder = registry_dir(ref_path, root)
    name = safe_name(name)
    transform = read_transform(folder / f"{name}.tfm")
    npz = folder / f"{name}.npz"
    if npz.exists():
        d = np.load(npz)
        fx, mv = d["pts_fixed_um"], d["pts_moving_um"]
    else:
        fx = mv = np.empty((0, 3))
    js = folder / f"{name}.json"
    meta = json.loads(js.read_text(encoding="utf-8")) if js.exists() else {}
    meta.setdefault("name", name)
    return transform, fx, mv, meta


def delete_transform(ref_path: str | Path, name: str,
                     root: str | Path | None = None) -> None:
    """Remove a stored transform (all three files)."""
    folder = registry_dir(ref_path, root)
    name = safe_name(name)
    for ext in (".tfm", ".npz", ".json"):
        f = folder / f"{name}{ext}"
        if f.exists():
            f.unlink()


# ----------------------------------------------------------------------------
# Full-resolution fusion
# ----------------------------------------------------------------------------

@dataclass
class FusionChannel:
    """One output channel of :func:`fuse_channels_to_ims`.

    Attributes
    ----------
    path : Path
        Source ``.ims`` file.
    channel : int
        Channel index in that file.
    transform : sitk.Transform or None
        Reference-to-source map.  ``None`` copies the channel through
        unchanged, which requires the source to share the reference file's
        level-0 grid (the reference file itself, in practice).
    level : int
        Source pyramid level to resample from (ignored when copied through).
    name, color : optional
        Output channel name and (R, G, B) colour; default to the source
        file's metadata.
    voxel_scale : (z, y, x), optional
        Per-axis multipliers on the source voxel size -- the metadata
        correction / pre-scale used when the transform was fitted.  The
        transform lives in that scaled frame, so the same ratios are needed
        here for the resample grid to agree with it.
    value_offset : int
        Subtracted from the source before writing (0 keeps stored values,
        so a ``.dicom.json`` mapping of the source still applies).
    """

    path: Path
    channel: int
    transform: sitk.Transform | None = None
    level: int = 0
    name: str | None = None
    color: tuple[float, float, float] | None = None
    voxel_scale: Sequence[float] | None = None
    value_offset: int = 0

    def __post_init__(self) -> None:
        self.path = Path(self.path)
        self.channel = int(self.channel)
        self.level = int(self.level)


def fuse_channels_to_ims(
    ref_path: str | Path,
    channels: Sequence[FusionChannel],
    out_path: str | Path,
    ref_voxel_scale: Sequence[float] | None = None,
    slab_z: int = 16,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Resample every requested channel into the reference level-0 grid and
    stream them into one multi-channel ``.ims``.

    The reference file's full-resolution grid is the output space.  Channels
    with ``transform=None`` are copied through; every other channel is
    loaded at its *level* and resampled slab by slab through its transform,
    so peak memory is one source volume plus one slab.  Sources are handled
    one after another (the writer produces channels sequentially), so many
    channels of a large file cost no more memory than one.

    All output is ``uint16``: uint8 sources are promoted (x257) so every
    channel shares one dtype, float sources are rounded and clipped.

    Parameters
    ----------
    ref_path : path
        Reference ``.ims`` whose grid and geometry the output inherits.
    channels : sequence of FusionChannel
        Output channels in order.
    out_path : path
        Destination ``.ims``.
    ref_voxel_scale : (z, y, x), optional
        Voxel-size correction applied to the reference at registration
        time; the output file is written with the corrected metadata.
    slab_z : int
        Z-slices per streamed slab.
    progress : callable, optional
        ``progress(done, total)`` forwarded from the writer.
    """
    ref_path, out_path = Path(ref_path), Path(out_path)
    channels = list(channels)
    if not channels:
        raise ValueError("no channels to fuse")
    geom = read_geometry(ref_path)
    nz, ny, nx = geom.shape_zyx
    if ref_voxel_scale is not None:
        r = [float(v) for v in ref_voxel_scale]
        geom.voxel_um = [v * f for v, f in zip(geom.voxel_um, r)]
        # ext vectors are (x, y, z); voxel ratios are (z, y, x)
        geom.ext_min = [e * f for e, f in zip(geom.ext_min, r[::-1])]
        geom.ext_max = [e * f for e, f in zip(geom.ext_max, r[::-1])]
    dz, dy, dx = geom.voxel_um

    # --- per-source metadata, validated up front ------------------------
    # HDF5 access is delicate across threads: opening or closing a file from
    # the writer's prefetch worker while the main thread writes chunks
    # breaks HDF5's API context, and h5py's close() invalidates every open
    # object of that file -- fatal when the same file is read twice (the
    # same-file case).  So: gather everything that needs its own open here,
    # then open each file exactly once and only *read datasets* through
    # those handles until the writer is done.
    geoms: dict[Path, ImsGeometry] = {}
    dtypes: dict[tuple, np.dtype] = {}
    level_info: dict[tuple, dict] = {}
    names, colors = [], []
    for spec in channels:
        g = geoms.get(spec.path)
        if g is None:
            g = geoms[spec.path] = read_geometry(spec.path)
        if spec.channel >= len(g.channel_names):
            raise ValueError(f"{spec.path.name} has no channel {spec.channel}")
        level = 0 if spec.transform is None else spec.level
        if spec.transform is None and tuple(g.shape_zyx) != (nz, ny, nx):
            raise ValueError(
                f"{spec.path.name} channel {spec.channel}: copy-through needs "
                f"the reference grid {(nz, ny, nx)}, source is "
                f"{tuple(g.shape_zyx)} -- assign a transform")
        key = (spec.path, level, spec.channel)
        if key not in level_info:
            levels = list_levels(spec.path, spec.channel)
            info = next((d for d in levels if d["level"] == level), None)
            if info is None:
                raise ValueError(f"{spec.path.name} has no level {level} "
                                 f"for channel {spec.channel}")
            level_info[key] = info
            with h5py.File(str(spec.path), "r") as f:
                dtypes[key] = f[_data_path(level, spec.channel)].dtype
        names.append(spec.name or g.channel_names[spec.channel])
        colors.append(tuple(spec.color) if spec.color is not None
                      else tuple(g.channel_colors[spec.channel]))

    handles: dict[Path, h5py.File] = {}
    # one resampling source in memory at a time: read_slab is called from
    # the writer's single prefetch worker, strictly in channel order, so a
    # one-entry cache never thrashes
    cache: dict = {}

    def _source(spec: FusionChannel) -> sitk.Image:
        key = (spec.path, spec.level, spec.channel, spec.value_offset,
               tuple(spec.voxel_scale) if spec.voxel_scale else None)
        if cache.get("key") != key:
            cache.clear()
            info = level_info[(spec.path, spec.level, spec.channel)]
            lz, ly, lx = info["shape_zyx"]
            dset = handles[spec.path][_data_path(spec.level, spec.channel)]
            vol = dset[:lz, :ly, :lx].astype(np.float32)
            voxel, origin = info["voxel_um"], info["origin_um"]
            if spec.voxel_scale is not None:
                r = [float(v) for v in spec.voxel_scale]
                voxel = tuple(v * f for v, f in zip(voxel, r))
                origin = tuple(v * f for v, f in zip(origin, r))
            if spec.value_offset:
                vol -= float(spec.value_offset)
            cache["key"] = key
            cache["img"] = to_sitk(vol, voxel, origin)
            del vol
        return cache["img"]

    def _to_uint16(arr: np.ndarray, src_dtype: np.dtype) -> np.ndarray:
        if src_dtype == np.uint16:
            return arr
        if src_dtype == np.uint8:
            return arr.astype(np.uint16) * np.uint16(257)
        return np.clip(np.rint(arr.astype(np.float32)), 0, 65535
                       ).astype(np.uint16)

    def read_slab(c: int, z0: int, z1: int) -> np.ndarray:
        spec = channels[c]
        if spec.transform is None:
            d = handles[spec.path][_data_path(0, spec.channel)][z0:z1, :ny, :nx]
            return _to_uint16(d, dtypes[(spec.path, 0, spec.channel)])
        ref = sitk.Image(int(nx), int(ny), int(z1 - z0), sitk.sitkFloat32)
        ref.SetSpacing((dx, dy, dz))
        ref.SetOrigin((0.0, 0.0, z0 * dz))
        warped = sitk.Resample(_source(spec), ref, spec.transform,
                               sitk.sitkLinear, 0.0, sitk.sitkFloat32)
        arr = sitk.GetArrayFromImage(warped)
        if dtypes[(spec.path, spec.level, spec.channel)] == np.uint8:
            arr *= 257.0
        return np.clip(np.rint(arr), 0, 65535).astype(np.uint16)

    try:
        for path in geoms:
            handles[path] = h5py.File(str(path), "r")
        write_ims_streamed(
            out_path,
            (len(channels), nz, ny, nx),
            np.uint16,
            read_slab,
            geometry=ImsGeometry(
                shape_zyx=(nz, ny, nx), voxel_um=list(geom.voxel_um),
                ext_min=list(geom.ext_min), ext_max=list(geom.ext_max),
                unit=geom.unit,
            ),
            channel_names=names,
            channel_colors=colors,
            shuffle=True,
            slab_z=slab_z,
            progress=progress,
        )
    finally:
        cache.clear()
        for h in handles.values():
            h.close()
    return out_path


def fuse_to_ims(
    ls_path: str | Path,
    ct_path: str | Path,
    transform: sitk.Transform,
    out_path: str | Path,
    ls_channels: Sequence[int] | None = None,
    ct_level: int = 0,
    ct_channel_name: str = "uCT (stored)",
    ct_color: tuple[float, float, float] = (1.0, 1.0, 1.0),
    slab_z: int = 16,
    ls_voxel_scale: Sequence[float] | None = None,
    ct_voxel_scale: Sequence[float] | None = None,
    progress: Callable[[int, int], None] | None = None,
) -> Path:
    """Two-file special case of :func:`fuse_channels_to_ims`: all (or the
    listed) channels of *ls_path* copied through, channel 0 of *ct_path*
    warped in as the last channel.  Kept for the original uCT workflow."""
    if ls_channels is None:
        ls_channels = list(range(count_channels(ls_path)))
    specs = [FusionChannel(ls_path, c) for c in ls_channels]
    specs.append(FusionChannel(ct_path, 0, transform=transform, level=ct_level,
                               name=ct_channel_name, color=ct_color,
                               voxel_scale=ct_voxel_scale))
    return fuse_channels_to_ims(ls_path, specs, out_path,
                                ref_voxel_scale=ls_voxel_scale,
                                slab_z=slab_z, progress=progress)
