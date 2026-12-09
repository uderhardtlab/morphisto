"""
src/chalign
Multi-channel alignment of cleared-tissue lightsheet volumes (ECi).

Phase 1 (this package state): measure the inter-channel displacement field
by sparse 3D block matching, clean it, relate it to acquisition geometry
(depth below the surface, sheet path, position in the field of view) and
diagnose which transform model the data needs.  See
``docs/CHANNEL_ALIGNMENT_PLAN_v2.md`` for the full design.

Modules
-------
volume       Block access to one IMS file, channel table with wavelengths.
blockmatch   Grid planning, generalised 3D phase correlation, cleaning.
descriptors  Depth below surface, sheet path length, field-of-view position.
diagnose     Model ladder with spatial cross-validation, physical summary.
plots        Matplotlib figures of the displacement map and diagnosis.
viewer       napari layers (images, displacement vectors).
session      Notebook state, persistence.
param_help   What every notebook parameter does (tooltips, parameter guides).

Coordinate convention
---------------------
Physical micrometres, (z, y, x) order, in the ``fusion_pipeline`` frame: the
centre of the first level-0 voxel is the origin, and level ``L`` has origin
``(voxel_L - voxel_0) / 2``.  A displacement ``u`` at reference position
``x`` means the structure seen at ``x`` in the reference channel appears at
``x + u`` in the moving channel (``T(x) = x + u`` maps reference to moving).
"""
