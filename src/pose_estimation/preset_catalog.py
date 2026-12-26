from collections.abc import Mapping
from enum import Enum
from importlib.resources import files
from importlib.resources.abc import Traversable
from pathlib import Path
from typing import ClassVar, cast

import yaml
from dataclass_initializer import DataclassInitializer
from model_downloader import ModelWeights

from .preset_settings import PresetSettings
from .weights import PoseWeightsCatalog


class PresetCatalog[SettingsT: PresetSettings, MethodT: Enum]:
    """
    Reads the YAML presets shipped with the package, and YAML files of the same format, into one settings type.

    Presets live in ``config/<group>/<method>/<name>.yaml`` inside the package, mirroring ``models/<group>/``, e.g.
    ``config/top_down/rtmpose/m_body7_256x192.yaml``, one per catalog weights and named after them; each holds the
    settings in one section, ``top_down``, ``bottom_up`` or ``lifter``, with the method and its parameters, built by
    ``DataclassInitializer`` (enums by value, unknown keys rejected). ``TOP_DOWN_PRESETS``, ``BOTTOM_UP_PRESETS`` and
    ``LIFTER_PRESETS`` are the catalogs of the three settings types.

    Parameters
    ----------
    settings_type : type[SettingsT]
        Settings dataclass of the presets.
    section : str
        Key of the settings in each preset file.
    group : str
        Folder of ``config/`` holding the presets, the name of the model group: ``top_down``, ``bottom_up`` or
        ``lifting``.

    Raises
    ------
    ValueError
        If ``section`` or ``group`` is empty.
    """

    PACKAGE: ClassVar[str] = "pose_estimation"
    PRESET_DIRECTORY: ClassVar[str] = "config"
    PRESET_SUFFIX: ClassVar[str] = ".yaml"

    def __init__(self, settings_type: type[SettingsT], section: str, group: str) -> None:
        if not section or not group:
            raise ValueError("section and group must not be empty.")
        self.settings_type: type[SettingsT] = settings_type
        self.section: str = section
        self.group: str = group

    def names(self, method: MethodT) -> tuple[str, ...]:
        """
        Names of the presets of one method.

        Parameters
        ----------
        method : MethodT
            Method whose presets are listed.

        Returns
        -------
        tuple[str, ...]
            Preset names in alphabetical order, e.g. ``("l_body7_256x192", ...)``.
        """
        return tuple(
            sorted(
                entry.name.removesuffix(self.PRESET_SUFFIX)
                for entry in self._method_directory(method).iterdir()
                if entry.name.endswith(self.PRESET_SUFFIX)
            )
        )

    def load(self, method: MethodT, name: str) -> SettingsT:
        """
        Read a preset shipped with the package.

        Parameters
        ----------
        method : MethodT
            Method of the preset.
        name : str
            Preset name, e.g. ``"m_body7_256x192"``.

        Returns
        -------
        SettingsT
            Settings of the preset.

        Raises
        ------
        KeyError
            If the method has no preset of that name.
        """
        if name not in self.names(method):
            raise KeyError(f"{method} has no preset {name!r}. available: {list(self.names(method))}")
        preset: Traversable = self._method_directory(method) / f"{name}{self.PRESET_SUFFIX}"
        return self.parse(preset.read_text(encoding="utf-8"), source=f"{self.group}/{method.value}/{name}")

    def weights_of(self, method: MethodT, name: str) -> ModelWeights:
        """
        Look up the catalog weights of a preset shipped with the package: sources, digests, licensing and origin.

        Parameters
        ----------
        method : MethodT
            Method of the preset.
        name : str
            Preset name.

        Returns
        -------
        model_downloader.ModelWeights
            Catalog entry of the preset's weights; its ``license`` combines the weights license with the terms of
            the training data.

        Raises
        ------
        KeyError
            If the method has no preset of that name, or its weights are not in ``PoseWeightsCatalog``.
        """
        return PoseWeightsCatalog.get(self.load(method, name).weights)

    def load_file(self, path: Path) -> SettingsT:
        """
        Read a YAML file in the preset format, e.g. a copied and edited preset.

        Parameters
        ----------
        path : Path
            YAML file with the settings section.

        Returns
        -------
        SettingsT
            Settings of the file.

        Raises
        ------
        FileNotFoundError
            If the file does not exist.
        """
        if not path.is_file():
            raise FileNotFoundError(f"no settings file at {path}")
        return self.parse(path.read_text(encoding="utf-8"), source=str(path))

    def parse(self, document_text: str, source: str) -> SettingsT:
        """
        Read settings from the text of a YAML document in the preset format.

        Parameters
        ----------
        document_text : str
            YAML document with the settings section.
        source : str
            Where the document comes from, for error messages.

        Returns
        -------
        SettingsT
            Settings of the document.

        Raises
        ------
        TypeError
            If the document is not a mapping.
        KeyError
            If it has no settings section.
        ValueError
            If a field is unknown, missing or invalid.
        """
        document: object = yaml.safe_load(document_text)
        if not isinstance(document, Mapping):
            raise TypeError(f"{source} must hold a mapping. got {type(document).__name__}")
        section: object = cast(Mapping[object, object], document).get(self.section)
        if not isinstance(section, Mapping):
            raise KeyError(f"{source} must have a {self.section!r} mapping.")
        values: dict[str, object] = {str(key): value for key, value in cast(Mapping[object, object], section).items()}
        return DataclassInitializer.build(self.settings_type, values)

    def _method_directory(self, method: MethodT) -> Traversable:
        return files(self.PACKAGE) / self.PRESET_DIRECTORY / self.group / str(method.value)
