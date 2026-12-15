"""Universal Brain Sim: Zero-SGD, trace-gated simulator extraction from facebook/universal-brain-*."""

from .controls import (
    random_operator,
    shuffled_operator,
    size_only_operator,
    size_only_similarity,
)
from .dynamics import ReferenceBrain
from .encoder import (
    UniversalBrainEncoder,
    extract_directed_jacobian,
    numpy_encoder_forward,
    probe_crossmodal_coupling,
    verify_encoder_replay,
)
from .extract import (
    extract_brain_operator,
    extract_multiscale_operator,
    project_weights_through_up,
    resolve_checkpoint_path,
)
from .hopf import CompiledHopfBrain, HopfBrain, verify_hopf_replay
from .operator import (
    MODALITY_NAMES,
    N_FMRI_PARCELS,
    N_GLASSER_CORTEX,
    N_GLASSER_HEMI,
    BrainOperator,
    build_coupling_operator,
    build_directed_operator,
    centered_cosine_matrix,
    fuse_operators,
    parcel_gram_features,
    spectral_norm,
)
from .torch_brain import (
    SPEC_CORRELATION,
    SPEC_RELATIVE_ERROR,
    CompiledBrain,
    passes_trace_spec,
    trace_errors,
    verify_torch_replay,
)
from .validation import (
    evaluate_cabnp_network_modularity,
    evaluate_hemispheric_connectome_symmetry,
    evaluate_homotopic_symmetry,
    evaluate_modality_clustering,
    evaluate_stimulation_propagation,
    evaluate_virtual_lesion_diaschisis,
    summarize_operator,
)

__all__ = [
    "BrainOperator",
    "CompiledBrain",
    "CompiledHopfBrain",
    "HopfBrain",
    "MODALITY_NAMES",
    "N_FMRI_PARCELS",
    "N_GLASSER_CORTEX",
    "N_GLASSER_HEMI",
    "ReferenceBrain",
    "SPEC_CORRELATION",
    "SPEC_RELATIVE_ERROR",
    "UniversalBrainEncoder",
    "build_coupling_operator",
    "build_directed_operator",
    "centered_cosine_matrix",
    "extract_directed_jacobian",
    "numpy_encoder_forward",
    "probe_crossmodal_coupling",
    "verify_encoder_replay",
    "evaluate_cabnp_network_modularity",
    "evaluate_hemispheric_connectome_symmetry",
    "evaluate_homotopic_symmetry",
    "evaluate_modality_clustering",
    "evaluate_stimulation_propagation",
    "evaluate_virtual_lesion_diaschisis",
    "extract_brain_operator",
    "extract_multiscale_operator",
    "fuse_operators",
    "parcel_gram_features",
    "passes_trace_spec",
    "project_weights_through_up",
    "random_operator",
    "resolve_checkpoint_path",
    "shuffled_operator",
    "size_only_operator",
    "size_only_similarity",
    "spectral_norm",
    "summarize_operator",
    "trace_errors",
    "verify_hopf_replay",
    "verify_torch_replay",
]
