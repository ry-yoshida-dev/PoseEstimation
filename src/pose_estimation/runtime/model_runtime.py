from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from inference_engine import GraphRuntime, RuntimeKind, RuntimeSettings
from license_kit import LicenseExpression, UseAssessment
from model_downloader import ModelDownloader

from ..weights import ResolvedWeights, WeightsResolver
from .loaded_graph import LoadedGraph


class ModelRuntime:
    """
    The runtime checks and graph loading every settings type shares.

    A model supports some of the runtimes of ``RuntimeSettings``; with ``triton`` it is called on a server under
    ``triton_model_name`` and its weights are only assessed for the intended use, otherwise they are resolved to local
    files (downloaded and verified for catalog names) and opened by the model's own loader.
    """

    @staticmethod
    def check(
        settings: RuntimeSettings, runtimes: frozenset[RuntimeKind], triton_model_name: str | None, model: str
    ) -> None:
        """
        Check that a model runs with the configured runtime.

        Parameters
        ----------
        settings : RuntimeSettings
            Settings naming the runtime.
        runtimes : frozenset[RuntimeKind]
            Runtimes the model supports.
        triton_model_name : str | None
            Name of the model on the Triton server.
        model : str
            Name of the model for error messages.

        Raises
        ------
        ValueError
            If the model does not support the runtime, or ``triton`` is configured without ``triton_model_name``.
        """
        if settings.runtime not in runtimes:
            supported: str = " or ".join(sorted(runtime.value for runtime in runtimes))
            raise ValueError(f"{model} runs with the {supported} runtime. got {settings.runtime.value}")
        if settings.runtime is RuntimeKind.TRITON and triton_model_name is None:
            raise ValueError("the triton runtime needs triton_model_name.")

    @staticmethod
    def load(
        settings: RuntimeSettings,
        *,
        weights: str,
        triton_model_name: str | None,
        model_downloader: ModelDownloader,
        licensing: LicenseExpression | None,
        companions: tuple[str, ...],
        open_local: Callable[[ResolvedWeights], GraphRuntime] | None = None,
    ) -> LoadedGraph:
        """
        Open the graph of a model with the configured runtime, checking the intended use before anything is fetched.

        Parameters
        ----------
        settings : RuntimeSettings
            Device, precision and runtime.
        weights : str
            Catalog name or local path of the weights; with ``triton``, used for the use assessment only.
        triton_model_name : str | None
            Name of the model on the Triton server.
        model_downloader : ModelDownloader
            Downloader with its cache, hub settings and use policy.
        licensing : LicenseExpression | None
            Licensing of local weights, needed to check a use policy against them.
        companions : tuple[str, ...]
            Companion files of local weights, such as a transformers ``config.json``.
        open_local : Callable[[ResolvedWeights], GraphRuntime] | None
            Loader of resolved weights; None opens them as an exported graph with ``settings.open_graph``.

        Returns
        -------
        LoadedGraph
            The graph and the use assessment.

        Raises
        ------
        license_kit.UseRestrictionError
            If the licensing does not permit the intended use.
        FileNotFoundError
            If local weights do not exist.
        """
        assessment: UseAssessment | None
        if settings.runtime is RuntimeKind.TRITON:
            assessment = WeightsResolver.assess(weights, model_downloader, licensing)
            return LoadedGraph(settings.open_graph(Path(), str(triton_model_name)), assessment)
        resolved: ResolvedWeights = WeightsResolver.resolve(weights, model_downloader, companions, licensing)
        graph: GraphRuntime = (
            settings.open_graph(resolved.path.parent, resolved.path.name)
            if open_local is None
            else open_local(resolved)
        )
        return LoadedGraph(graph, resolved.assessment)
