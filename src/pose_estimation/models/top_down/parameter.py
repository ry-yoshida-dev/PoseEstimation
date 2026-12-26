from __future__ import annotations

from abc import ABC, abstractmethod

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings
from model_downloader import DownloadedModel

from ...keypoints import StandardLayout
from .keypoint_decoder import KeypointDecoder


class TopDownParameters(ABC):
    """
    Base class of the parameters of one top-down method: what only that method needs to load and decode its model.

    Each method's dataclass holds only its own fields and is built from the ``parameters`` section of
    ``TopDownSettings`` by ``DataclassInitializer``; the fields every method shares stay in the settings.
    """

    @property
    @abstractmethod
    def runtimes(self) -> frozenset[RuntimeKind]:
        """
        Runtimes the method's models run with.

        Returns
        -------
        frozenset[RuntimeKind]
            The supported runtimes.
        """

    @property
    def companions(self) -> tuple[str, ...]:
        """
        Companion files of local weights, such as a transformers ``config.json``.

        Returns
        -------
        tuple[str, ...]
            Paths of the companion files; none by default.
        """
        return ()

    def check_layout(self, layout: StandardLayout) -> None:
        """
        Check that the parameters predict the keypoint layout of the settings; every layout passes by default.

        Parameters
        ----------
        layout : StandardLayout
            Layout of the settings.
        """

    @abstractmethod
    def build_decoder(self, input_width: int, input_height: int) -> KeypointDecoder:
        """
        Build the decoder of the model's outputs.

        Parameters
        ----------
        input_width : int
            Model input width in pixels.
        input_height : int
            Model input height in pixels.

        Returns
        -------
        KeypointDecoder
            The decoder.
        """

    @abstractmethod
    def open_graph(self, model: DownloadedModel, runtime: RuntimeSettings, layout: StandardLayout) -> GraphRuntime:
        """
        Open the model of local weights with the configured runtime.

        Parameters
        ----------
        model : DownloadedModel
            Local weight files.
        runtime : RuntimeSettings
            Device, precision and runtime.
        layout : StandardLayout
            Layout the model must predict.

        Returns
        -------
        GraphRuntime
            The model graph taking normalized crops.
        """
