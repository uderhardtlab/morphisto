"""
Advanced registration methods for IBEX multi-round alignment.
"""

from .optical_flow import (
    optical_flow_register,
    apply_flow_to_channel,
    clahe_normalize,
    OpticalFlowResult,
    FlowMethod,
)
from .block_match_tps import (
    block_match_register,
    apply_block_to_channel,
    BlockMatchResult,
)
from .per_slice_affine import (
    per_slice_affine_register,
    apply_affine_to_channel,
    PerSliceAffineResult,
)

__all__ = [
    "optical_flow_register",
    "apply_flow_to_channel",
    "block_match_register",
    "apply_block_to_channel",
    "per_slice_affine_register",
    "apply_affine_to_channel",
    "clahe_normalize",
    "OpticalFlowResult",
    "BlockMatchResult",
    "PerSliceAffineResult",
    "FlowMethod",
]
