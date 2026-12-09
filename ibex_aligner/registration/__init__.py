from ibex_aligner.registration.coarse import coarse_register, RigidTransform
from ibex_aligner.registration.affine import affine_register
from ibex_aligner.registration.deformable import (
    demons_register,
    bspline_register,
    syn_register,
)
from ibex_aligner.registration.per_slice import (
    per_slice_register,
    apply_per_slice_to_channel,
    PerSliceResult,
)
from ibex_aligner.registration.rigid_landmark import (
    rigid_landmark_register,
    apply_rigid_to_channel,
    apply_combined_to_channel,
    RigidResult,
    CombinedResult,
)
