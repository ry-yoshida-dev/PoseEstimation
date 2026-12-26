from __future__ import annotations

import torch
from inference_engine import GraphRuntime
from license_kit import UseAssessment

from ..keypoints import KeypointLayout


class PoseModel:
    """
    A loaded pose model: its graph, the keypoint layout it works in and the use assessment of its weights.

    The top-down and bottom-up estimators and the lifter share these properties through this class.

    Parameters
    ----------
    graph : GraphRuntime
        The model graph.
    layout : KeypointLayout
        Keypoint layout the model predicts or lifts.
    use_assessment : UseAssessment | None
        Assessment of the intended use of the weights, when a use policy was checked.
    """

    def __init__(self, graph: GraphRuntime, layout: KeypointLayout, use_assessment: UseAssessment | None) -> None:
        self._graph: GraphRuntime = graph
        self._layout: KeypointLayout = layout
        self._use_assessment: UseAssessment | None = use_assessment

    @property
    def layout(self) -> KeypointLayout:
        """
        Keypoint layout the model predicts or lifts.

        Returns
        -------
        KeypointLayout
            The layout.
        """
        return self._layout

    @property
    def device(self) -> torch.device:
        """
        Device the model computes on, where the tensor API returns its results.

        Returns
        -------
        torch.device
            The graph's tensor device.
        """
        return self._graph.tensor_device

    @property
    def use_assessment(self) -> UseAssessment | None:
        """
        Requirements, such as attribution, the intended use of the weights brings into effect.

        Returns
        -------
        UseAssessment | None
            The assessment, or None when no use policy was checked.
        """
        return self._use_assessment
