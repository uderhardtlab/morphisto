"""Isotropic reconstruction of confocal stacks (CARE-iso).

Learns the missing axial resolution of a stack from the stack itself: the
lateral planes are degraded to the axial blur and sampling of the Z axis, a
2D network learns to undo that, and it is applied to the XZ and YZ planes of
the Z-upsampled stack.  Frames: um, axes (z, y, x).
"""

from __future__ import annotations

FORMAT_VERSION = 1  # layout of the .careiso.json record


class CareIsoError(ValueError):
    """Base class of every refusal of the package; the message is one line."""
