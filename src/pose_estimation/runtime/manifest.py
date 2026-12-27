from __future__ import annotations

from dataclasses import dataclass
from typing import override

from inference_engine import ExportManifest


@dataclass(frozen=True, kw_only=True)
class PoseExportManifest(ExportManifest):
    """
    What every export of a pose model records, the base of the manifest of each backend that can be exported.

    A pose model is one graph. A backend's manifest names its file and adds what only that backend checks when the
    export is loaded.

    Attributes
    ----------
    runtime : RuntimeKind
        ``ONNX`` when the graph is a file of the directory, ``TRITON`` when it is served by Triton.
    source_weights : str
        ``weights`` of the settings the graph was exported from, a catalog name or local path, whose licensing a
        loaded export is assessed against.
    graph : str
        The graph: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``runtime`` is ``PYTORCH`` or the graph name is blank.
    """

    source_weights: str
    graph: str

    @override
    def recorded_graphs(self) -> dict[str, str]:
        """
        Name of the graph of the export.

        Returns
        -------
        dict[str, str]
            ``graph``, under the role of the same name.
        """
        return {"graph": self.graph}
