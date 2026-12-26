from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

from inference_engine import RuntimeKind

from ...runtime import LoadedGraph

if TYPE_CHECKING:
    from .estimator import BottomUpPoseEstimator
    from .settings import BottomUpSettings


class BottomUpParameters(ABC):
    """
    Base class of the parameters of one bottom-up method: what only that method needs to run and filter its model.

    Each method's dataclass holds only its own fields and is built from the ``parameters`` section of
    ``BottomUpSettings`` by ``DataclassInitializer``; the fields every method shares stay in the settings.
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
    def check_weights(self, weights: str) -> None:
        """
        Check the parameters against what is known about the weights.

        Parameters
        ----------
        weights : str
            Catalog name or local path of the weights.
        """

    @abstractmethod
    def build_estimator(self, loaded: LoadedGraph, settings: BottomUpSettings) -> BottomUpPoseEstimator:
        """
        Build the estimator of a loaded graph.

        Parameters
        ----------
        loaded : LoadedGraph
            The graph and the use assessment of its weights.
        settings : BottomUpSettings
            The settings, for the fields every method shares.

        Returns
        -------
        BottomUpPoseEstimator
            The estimator.
        """
