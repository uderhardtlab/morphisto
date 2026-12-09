"""Spheres at label centroids, round in micrometres whatever the anisotropy.

A sphere stands in for a nucleus where its mask is hard to judge or too
ragged to seed from: the F notebook shows, annotates and measures cells as
centroid spheres, the G notebook can seed the watershed with them.  The
sphere is centred on the voxel nearest to the centroid (always included);
its radius along Z can be set apart.  Painted together, overlapping spheres
share their voxels by the nearest centre, so every voxel names one cell.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence, Tuple

import numpy as np
from scipy import ndimage


def label_centroids(labels: np.ndarray) -> Dict[int, np.ndarray]:
    """Centre of mass (voxel coordinates) of every label > 0, each from its
    own bounding box -- one pass over the volume, not one per label."""
    centroids = {}
    for label_id, box in enumerate(ndimage.find_objects(labels), start=1):
        if box is not None:
            coords = np.nonzero(labels[box] == label_id)
            centroids[label_id] = np.array([c.mean() + s.start
                                            for c, s in zip(coords, box)])
    return centroids


def sphere_distance(centroid: Sequence[float], spacing: Sequence[float],
                    radius_um: float, z_radius_um: Optional[float],
                    shape: Sequence[int]) -> Tuple[Tuple[slice, ...], np.ndarray]:
    """Bounding box of one sphere and each voxel's squared distance from its
    centre in sphere radii (1 = surface).

    Parameters
    ----------
    centroid : sequence of float
        (z, y, x) in voxels; the sphere is centred on the nearest voxel.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    radius_um : float
        Radius in XY (and Z unless *z_radius_um*).
    z_radius_um : float or None
        Radius along Z; None for a round sphere.
    shape : sequence of int
        Volume shape: the box is cut at its edges.

    Returns
    -------
    region : tuple of slice
    distance : np.ndarray
        Shaped like the region.
    """
    semi_axes = (z_radius_um or radius_um, radius_um, radius_um)
    centre = [int(round(c)) for c in centroid]
    reach = [int(r / v + 1e-9) for r, v in zip(semi_axes, spacing)]
    region = tuple(slice(max(0, c - r), min(n, c + r + 1))
                   for c, r, n in zip(centre, reach, shape))
    axes = np.ogrid[tuple(slice(s.start, s.stop) for s in region)]
    distance = sum(((a - c) * v / r) ** 2
                   for a, c, v, r in zip(axes, centre, spacing, semi_axes))
    return region, distance


def inside(distance: np.ndarray) -> np.ndarray:
    """Voxels of a sphere (surface included, rounding tolerated)."""
    return distance <= 1 + 1e-9


def paint_spheres(shape: Sequence[int], centroids: Dict[int, Sequence[float]],
                  spacing: Sequence[float], radius_um: float,
                  z_radius_um: Optional[float] = None,
                  dtype=np.int32) -> np.ndarray:
    """Every centroid's sphere painted with its id; where spheres overlap a
    voxel goes to the nearest centre (in sphere radii), ties to the earlier
    id in *centroids*.

    Returns
    -------
    np.ndarray
        Label volume of *shape*.
    """
    spheres = np.zeros(shape, dtype)
    nearest = np.full(shape, np.inf, np.float32)
    for label_id, centroid in centroids.items():
        region, distance = sphere_distance(centroid, spacing, radius_um,
                                           z_radius_um, shape)
        within = inside(distance)
        # compared as stored in nearest: an exact tie stays a tie (float64
        # against its own float32 rounding would split it by rounding noise)
        distance = distance.astype(np.float32)
        take = within & (distance < nearest[region])
        nearest[region][take] = distance[take]
        spheres[region][take] = label_id
    return spheres
