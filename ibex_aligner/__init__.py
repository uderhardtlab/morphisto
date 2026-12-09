"""
IBEX Aligner — 3D volumetric registration for iterative IBEX staining rounds.

Aligns multi-round .IMS microscopy files using a 3-stage pipeline:
  1. Coarse: Phase correlation + optional CPD centroid alignment
  2. Affine: SimpleITK mutual-information-based affine registration
  3. Deformable: Demons / B-spline / SyN non-linear registration

Tile mode: registers individual tiles across rounds independently,
capturing local drift that a single global correction cannot.
"""

__version__ = "0.1.0"

from ibex_aligner.pipeline import IBEXAligner, PipelineConfig
from ibex_aligner.tile_pipeline import TileAligner, TileConfig
