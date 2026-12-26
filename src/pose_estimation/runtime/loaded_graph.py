from __future__ import annotations

from dataclasses import dataclass

from inference_engine import GraphRuntime
from license_kit import UseAssessment


@dataclass(frozen=True)
class LoadedGraph:
    """
    A model graph opened for its runtime, with the assessment of the intended use of its weights.

    Attributes
    ----------
    graph : GraphRuntime
        The graph.
    use_assessment : UseAssessment | None
        Requirements the intended use brings into effect, or None when no use policy was checked.
    """

    graph: GraphRuntime
    use_assessment: UseAssessment | None
