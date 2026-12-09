"""
Synthetic data for the tests of src/microsam2: blob volumes and small Imaris
and ImageJ files with a known voxel size, origin and channel table.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import tifffile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ims_writer import ImsGeometry, write_ims  # noqa: E402

VOXEL_UM = (0.5, 0.25, 0.25)  # (dz, dy, dx)
ORIGIN_XYZ = [10.0, 20.0, 5.0]  # ext_min of the synthetic .ims, Imaris order
CHANNEL_NAMES = ["Hoechst", "Iba1"]
CHANNEL_COLORS = [(0.0, 0.0, 1.0), (0.0, 1.0, 0.0)]


def blob_labels(
    shape: tuple[int, int, int],
    centres: list[tuple[float, float, float]],
    radii_um: list[float],
    voxel_um: tuple[float, float, float] = VOXEL_UM,
) -> np.ndarray:
    """Ellipsoidal objects, round in micrometres, labelled 1..n in order."""
    zz, yy, xx = np.meshgrid(*[np.arange(n) for n in shape], indexing="ij")
    labels = np.zeros(shape, dtype=np.uint32)
    for i, ((cz, cy, cx), r) in enumerate(zip(centres, radii_um), start=1):
        d2 = (
            ((zz - cz) * voxel_um[0]) ** 2
            + ((yy - cy) * voxel_um[1]) ** 2
            + ((xx - cx) * voxel_um[2]) ** 2
        )
        labels[d2 <= r**2] = i
    return labels


def blob_image(labels: np.ndarray, seed: int = 0) -> np.ndarray:
    """A uint16 'nuclear stain' of the labels: bright blobs, dim noisy background."""
    rng = np.random.default_rng(seed)
    image = 200.0 + rng.normal(0.0, 20.0, labels.shape)
    image[labels > 0] += 1800.0
    return np.clip(image, 0, 65535).astype(np.uint16)


def write_synthetic_ims(path: Path, shape=(12, 384, 320)) -> np.ndarray:
    """
    A two-channel .ims with a resolution pyramid.

    Returns
    -------
    np.ndarray
        The written ``(C, Z, Y, X)`` uint16 data.
    """
    rng = np.random.default_rng(1)
    data = rng.integers(0, 4000, size=(2,) + tuple(shape), dtype=np.uint16)
    geometry = ImsGeometry(
        shape_zyx=tuple(shape),
        voxel_um=list(VOXEL_UM),
        ext_min=list(ORIGIN_XYZ),
        channel_names=list(CHANNEL_NAMES),
        channel_colors=list(CHANNEL_COLORS),
    )
    write_ims(path, data, geometry=geometry)
    return data


def write_imagej_tiff(path: Path, data: np.ndarray, voxel_um=VOXEL_UM) -> None:
    """An ImageJ hyperstack ``(Z, Y, X)`` with its voxel size in the tags."""
    tifffile.imwrite(
        path,
        data,
        imagej=True,
        resolution=(1.0 / voxel_um[2], 1.0 / voxel_um[1]),
        metadata={"spacing": voxel_um[0], "unit": "um", "axes": "ZYX"},
    )
