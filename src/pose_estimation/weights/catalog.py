"""The weights the presets of this package name."""

from model_downloader import ModelCatalog

from .tables.motionbert import MOTIONBERT_WEIGHTS
from .tables.openmmlab import OPENMMLAB_WEIGHTS
from .tables.vitpose import VITPOSE_WEIGHTS

POSE_WEIGHTS: ModelCatalog = ModelCatalog(weights=(*OPENMMLAB_WEIGHTS, *VITPOSE_WEIGHTS, *MOTIONBERT_WEIGHTS))
"""
Every set of weights the presets of this package name, with its files, digests, licensing and origin.

The weights are declared per family under ``weights/tables``, each module citing its sources; the ViTPose checkpoints
are also found by their Hugging Face repository id, such as ``"usyd-community/vitpose-base-simple"``.
"""
