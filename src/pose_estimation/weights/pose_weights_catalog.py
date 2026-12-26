from __future__ import annotations

from functools import cache

from model_downloader import ModelCatalog, ModelWeights


class PoseWeightsCatalog:
    """
    Every set of weights the presets of this package name, with its files, digests, licensing and origin.

    The weights are declared per family under ``weights/tables``, each module citing its sources, with the score
    threshold of the suppression inside the RTMO graphs.
    """

    @classmethod
    def catalog(cls) -> ModelCatalog:
        """
        Return the catalog, built once per process.

        Returns
        -------
        ModelCatalog
            Weights of every family.
        """
        return _catalog()

    @classmethod
    def get(cls, name: str) -> ModelWeights:
        """
        Look up weights by name.

        Parameters
        ----------
        name : str
            Catalog name, e.g. ``"rtmpose-m-body7-256x192"``.

        Returns
        -------
        ModelWeights
            The weights.

        Raises
        ------
        model_downloader.UnknownModelError
            If the catalog has no weights of that name.
        """
        return _catalog().get(name)

    @classmethod
    def contains(cls, name: str) -> bool:
        """
        Whether the catalog declares weights of a name.

        Parameters
        ----------
        name : str
            Name to look up.

        Returns
        -------
        bool
            True for catalog names.
        """
        return name in _catalog()

    @classmethod
    def nms_score_threshold(cls, name: str) -> float | None:
        """
        Look up the score threshold of the non-maximum suppression inside a graph of the catalog.

        Parameters
        ----------
        name : str
            Catalog name, e.g. ``"rtmo-s-body7-640x640"``.

        Returns
        -------
        float | None
            The threshold below which the graph pads its output with filler rows (mmdeploy ``detail.json``
            ``codebase_config.post_processing.score_threshold``), or None for weights without suppression.

        Raises
        ------
        model_downloader.UnknownModelError
            If the catalog has no weights of that name.
        """
        _ = _catalog().get(name)
        return _nms_score_thresholds().get(name)


@cache
def _nms_score_thresholds() -> dict[str, float]:
    from .tables.openmmlab import OPENMMLAB_ARCHIVES

    return {
        archive.name: archive.nms_score_threshold
        for archive in OPENMMLAB_ARCHIVES
        if archive.nms_score_threshold is not None
    }


@cache
def _catalog() -> ModelCatalog:
    from .tables.motionbert import MOTIONBERT_WEIGHTS
    from .tables.openmmlab import OPENMMLAB_WEIGHTS
    from .tables.vitpose import VITPOSE_WEIGHTS

    return ModelCatalog.of((*OPENMMLAB_WEIGHTS, *VITPOSE_WEIGHTS, *MOTIONBERT_WEIGHTS))
