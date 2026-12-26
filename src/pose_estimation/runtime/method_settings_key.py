from __future__ import annotations

from dataclasses import fields
from typing import ClassVar

from inference_engine import RuntimeSettings


class MethodSettingsKey:
    """
    What makes two settings of a method equal: every field, with the method's parameters compared as built.

    Settings hold the parameters of their method as the mapping a config section writes, in which omitted fields take
    their defaults; two settings are equal when they build equal parameters and agree on every other field, as
    ClassReg's method configs compare.
    """

    PARAMETERS_FIELD: ClassVar[str] = "parameters"

    @classmethod
    def of(cls, settings: RuntimeSettings, parameters: object) -> tuple[object, ...]:
        """
        Build the comparison key of settings.

        Parameters
        ----------
        settings : RuntimeSettings
            Settings dataclass with a ``parameters`` mapping.
        parameters : object
            The parameters built from that mapping.

        Returns
        -------
        tuple[object, ...]
            The settings type, the built parameters and every other field value.
        """
        values: tuple[object, ...] = tuple(
            getattr(settings, field.name) for field in fields(settings) if field.name != cls.PARAMETERS_FIELD
        )
        return (type(settings), parameters, *values)
