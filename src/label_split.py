"""Split one nucleus label at centres the user places.

An undersegmented label -- two or more nuclei segmented as one -- is divided
among centres clicked in the viewer, one per nucleus.  Two cuts:

* ``'neck'`` -- a watershed on the label's own shape (distance to its edge,
  in um) from the centres: the pieces part where the merged nuclei narrow.
  A centre placed off the middle of its nucleus still gets its part; with
  no neck between the centres the cut falls halfway, as with ``'nearest'``.
* ``'nearest'`` -- every voxel to the nearest centre (in um): a straight cut
  halfway between the centres, for shapes without a usable neck.

Only the label's own voxels are divided; each one goes to exactly one piece.

Used by ``InteractiveCellClassifier.split_label`` (notebook F, review panel).
"""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy import ndimage
from skimage.segmentation import watershed

CUTS = ('neck', 'nearest')


def split_mask(mask: np.ndarray, centres: Sequence[Sequence[float]],
               spacing: Sequence[float], cut: str = 'neck') -> np.ndarray:
    """Divide *mask* among *centres*.

    Parameters
    ----------
    mask : np.ndarray
        Boolean 3D mask of the label (usually its bounding box).
    centres : sequence of (z, y, x)
        Voxel coordinates in *mask*, at least two; rounded to the nearest
        voxel, which must lie in the mask.
    spacing : sequence of float
        Voxel size (z, y, x) in um.
    cut : str
        ``'neck'`` or ``'nearest'`` (see the module docstring).

    Returns
    -------
    np.ndarray
        int32, shaped like *mask*: the piece of every mask voxel, 1..n in
        the order of *centres*; 0 outside the mask.

    Raises
    ------
    ValueError
        Fewer than two centres, a centre outside the mask, two centres on
        one voxel, or an unknown cut.
    """
    if cut not in CUTS:
        raise ValueError(f"cut must be one of {CUTS}, got {cut!r}")
    points = np.rint(np.asarray(centres, float)).astype(int).reshape(-1, 3)
    if len(points) < 2:
        raise ValueError('A split needs at least two centres')
    for i, point in enumerate(points, 1):
        if (np.any(point < 0) or np.any(point >= mask.shape)
                or not mask[tuple(point)]):
            raise ValueError(f'Centre {i} lies outside the label')
    if len(np.unique(points, axis=0)) < len(points):
        raise ValueError('Two centres fall on the same voxel')

    markers = np.zeros(mask.shape, np.int32)
    markers[tuple(points.T)] = np.arange(1, len(points) + 1)
    to_centre, index = ndimage.distance_transform_edt(markers == 0, sampling=spacing,
                                                      return_indices=True)
    nearest = markers[tuple(index)]
    if cut == 'nearest':
        return np.where(mask, nearest, 0).astype(np.int32)

    # Depth below the label's surface (padded: the box edge is not surface),
    # flooded from the centres deepest first.  Nothing counts as deeper than
    # the shallowest centre -- else the deeper one would flood the other's
    # part -- so the pieces meet where the label narrows below every centre
    # (the neck); without one, halfway: ties go to the nearest centre
    depth = ndimage.distance_transform_edt(np.pad(mask, 1), sampling=spacing)
    depth = depth[1:-1, 1:-1, 1:-1]
    depth = np.minimum(depth, depth[markers > 0].min())
    pieces = watershed(-depth + 1e-3 * to_centre, markers, mask=mask)
    # fragments no centre reaches (not connected) go to the nearest centre
    stray = mask & (pieces == 0)
    pieces[stray] = nearest[stray]
    return pieces.astype(np.int32)
