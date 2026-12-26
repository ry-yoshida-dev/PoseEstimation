from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings
from license_kit import UseAssessment
from model_downloader import DownloadedModel

if TYPE_CHECKING:
    from .lifter import PoseLifter
    from .settings import LifterSettings


class LifterParameters(ABC):
    """
    Base class of the parameters of one lifting method: what only that method needs to load and run its model.

    Each method's dataclass holds only its own fields and is built from the ``parameters`` section of
    ``LifterSettings`` by ``DataclassInitializer``; the fields every method shares stay in the settings.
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

    @abstractmethod
    def check_batch_size(self, max_batch_size: int) -> None:
        """
        Check that a model call can hold what the method puts in it.

        Parameters
        ----------
        max_batch_size : int
            Most clips per model call.
        """

    @abstractmethod
    def open_graph(self, model: DownloadedModel, runtime: RuntimeSettings) -> GraphRuntime:
        """
        Open the model of local weights with the configured runtime.

        Parameters
        ----------
        model : DownloadedModel
            Local weight files.
        runtime : RuntimeSettings
            Device, precision and runtime.

        Returns
        -------
        GraphRuntime
            The model graph.
        """

    @abstractmethod
    def build_lifter(
        self, graph: GraphRuntime, use_assessment: UseAssessment | None, settings: LifterSettings
    ) -> PoseLifter:
        """
        Build the lifter of a loaded graph.

        Parameters
        ----------
        graph : GraphRuntime
            The graph.
        use_assessment : UseAssessment | None
            Assessment of the intended use of the weights, or None without a use policy.
        settings : LifterSettings
            The settings, for the fields every method shares.

        Returns
        -------
        PoseLifter
            The lifter.
        """
