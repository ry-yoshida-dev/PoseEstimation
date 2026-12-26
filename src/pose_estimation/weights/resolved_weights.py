from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from license_kit import UseAssessment
from model_downloader import ModelWeights


@dataclass(frozen=True, kw_only=True)
class ResolvedWeights:
    """
    Local files of the weights an estimator loads.

    Attributes
    ----------
    path : Path
        Weight file.
    companion_paths : tuple[Path, ...]
        Companion files in the order the catalog lists them, such as a transformers ``config.json``.
    weights : ModelWeights | None
        Catalog declaration the files were downloaded from, or None for local files.
    assessment : UseAssessment | None
        Assessment of the intended use, whose requirements the application must fulfil, or None without a use policy.
    """

    path: Path
    companion_paths: tuple[Path, ...]
    weights: ModelWeights | None
    assessment: UseAssessment | None
