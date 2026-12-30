"""Resolves a specific computational method to the selected method ID."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping

from arcas.config import default_config_path, file_sha256, load_yaml_mapping

_METHOD_ID = re.compile(r"^[a-z0-9][a-z0-9-]*$")
_METHOD_FIELDS = {
    "functional",
    "model_artifact_id",
    "modal",
    "dispersion",
    "d3_damping",
    "d3_xc",
    "d3_three_body",
    "adsorbate_reference_set_id",
}


@dataclass(frozen=True, slots=True)
class CalculationMethod:
    """A read-only object representing one computation method usable in ARCAS.

    Parameters
    ----------
    method_id
        A short name chosen by the user. Currently registered are "oc20", "oc20-d3" for
        general/adsorption calculations, and "mpa" for bulk energy-above-hull calculations.
    functional
        The name of the exchange-correlation functional represented by the model and dispersion.
    model_artifact_id
        ID to locate the model checkpoint from ``resources/artifacts.yaml``.
    modal
        Name of the head to be used in the multimodal model.
    dispersion
        If dispersion is not used, it is None; currently supported values are "d3".
    d3_damping, d3_xc, d3_three_body
        Conditions required when using D3. If dispersion is not present, all values are None.
    adsorbate_reference_set_id
        The adsorbate reference set ID to be used with this method. This is not an option chosen
        by the user. Methods not used in adsorption calculations (e.g., bulk energy-above-hull
        specific ``mpa``) are ``None``. Querying the adsorbate reference energy with a ``None``
        method raises an error without substituting with another value.

    Behavior
    --------
    Does not create a real calculator or compute energies. Checks that a YAML method is
    consistent and preserves values to be passed to the calculator and calculation layers.
    """

    method_id: str
    functional: str
    model_artifact_id: str
    # Name of the modal in the multi-modal checkpoint (omni). Single-modal models like
    # SevenNet-0 have None.
    modal: str | None
    dispersion: str | None
    d3_damping: str | None
    d3_xc: str | None
    d3_three_body: bool | None
    adsorbate_reference_set_id: str | None

    def __post_init__(self) -> None:
        """Generate and immediately validate the combination of method ID and dispersion-related fields."""

        if not isinstance(self.method_id, str):
            raise TypeError("method_id must be a string")
        if not _METHOD_ID.fullmatch(self.method_id):
            raise ValueError(
                "method_id must use lowercase letters, numbers and hyphens: "
                f"{self.method_id!r}"
            )
        text_fields = {
            "functional": self.functional,
            "model_artifact_id": self.model_artifact_id,
        }
        # The single-mode model (zero) has no modes. If a value is present, it must be a
        # non-empty string.
        if self.modal is not None:
            text_fields["modal"] = self.modal
        # Methods not used for adsorption (e.g., bulk EAH-specific mpa) do not require a
        # reference set. If a value is provided, it must be a string; empty strings are not
        # allowed.
        if self.adsorbate_reference_set_id is not None:
            text_fields["adsorbate_reference_set_id"] = self.adsorbate_reference_set_id
        wrong_types = [
            name for name, value in text_fields.items() if not isinstance(value, str)
        ]
        if wrong_types:
            raise TypeError(f"calculation method fields must be strings: {wrong_types}")
        empty = [name for name, value in text_fields.items() if not value.strip()]
        if empty:
            raise ValueError(f"calculation method fields cannot be empty: {empty}")

        if self.dispersion is None:
            d3_values = (self.d3_damping, self.d3_xc, self.d3_three_body)
            if any(value is not None for value in d3_values):
                raise ValueError("D3 fields must all be null when dispersion is null")
            return
        if not isinstance(self.dispersion, str):
            raise TypeError("dispersion must be a string or null")
        if self.dispersion != "d3":
            raise ValueError(
                f"unsupported dispersion {self.dispersion!r}; currently only 'd3' is registered"
            )
        if self.d3_damping is None or self.d3_xc is None:
            raise ValueError("D3 requires non-empty d3_damping and d3_xc")
        if not isinstance(self.d3_damping, str) or not isinstance(self.d3_xc, str):
            raise TypeError("D3 requires d3_damping and d3_xc to be strings")
        if not self.d3_damping.strip() or not self.d3_xc.strip():
            raise ValueError("D3 requires non-empty d3_damping and d3_xc")
        if not isinstance(self.d3_three_body, bool):
            raise TypeError("D3 requires d3_three_body to be a boolean")

    def to_dict(self) -> dict[str, Any]:
        """Return a flat dictionary to be stored in calculation/provenance."""

        return {
            "method_id": self.method_id,
            "functional": self.functional,
            "model_artifact_id": self.model_artifact_id,
            "modal": self.modal,
            "dispersion": self.dispersion,
            "d3_damping": self.d3_damping,
            "d3_xc": self.d3_xc,
            "d3_three_body": self.d3_three_body,
            "adsorbate_reference_set_id": self.adsorbate_reference_set_id,
        }


class CalculationMethodRegistry:
    """List of registered CalculationMethod entries in versioned YAML.

    The ``from_yaml()`` method reads the file once and validates all entries. ``get(method_id)``
    returns an already-created immutable :class:`CalculationMethod`, so it does not re-read the
    YAML file for each calculation.
    """

    def __init__(
        self,
        methods: Mapping[str, CalculationMethod],
        *,
        source_path: Path,
        source_sha256: str,
    ) -> None:
        """Store verified method mappings along with their sources."""

        if not methods:
            raise ValueError("CalculationMethodRegistry cannot be empty")
        self._methods = MappingProxyType(dict(methods))
        self.source_path = source_path
        self.source_sha256 = source_sha256

    @classmethod
    def from_yaml(
        cls,
        path: str | Path | None = None,
    ) -> "CalculationMethodRegistry":
        """Return the entire calculation method registry by reading YAML.

        If the `path` input is omitted, it reads from
        `configs/methods/calculation_methods.yaml`. The returned object can be shared across the
        entire execution.
        """

        source = (
            default_config_path("methods/calculation_methods.yaml")
            if path is None
            else Path(path).expanduser().resolve()
        )
        document = load_yaml_mapping(source)
        if document.get("schema_version") != 1:
            raise ValueError(
                "unsupported calculation method schema_version: "
                f"{document.get('schema_version')!r}"
            )
        raw_methods = document.get("calculation_methods")
        if not isinstance(raw_methods, dict) or not raw_methods:
            raise ValueError(
                "YAML must contain a non-empty calculation_methods mapping"
            )

        methods: dict[str, CalculationMethod] = {}
        for raw_id, raw_values in raw_methods.items():
            if not isinstance(raw_id, str):
                raise TypeError("calculation method IDs must be strings")
            method_id = raw_id
            if not isinstance(raw_values, dict):
                raise ValueError(f"calculation method {method_id!r} must be a mapping")
            keys = set(raw_values)
            missing = sorted(_METHOD_FIELDS.difference(keys))
            unknown = sorted(keys.difference(_METHOD_FIELDS))
            if missing or unknown:
                raise ValueError(
                    f"calculation method {method_id!r} has missing={missing}, unknown={unknown}"
                )
            method = CalculationMethod(method_id=method_id, **dict(raw_values))
            methods[method_id] = method

        return cls(methods, source_path=source, source_sha256=file_sha256(source))

    @property
    def ids(self) -> tuple[str, ...]:
        """Return a tuple of registered method IDs in ascending order."""

        return tuple(sorted(self._methods))

    def get(self, method_id: str) -> CalculationMethod:
        """Return the method ID. Do not replace a missing name with another method."""

        if not isinstance(method_id, str):
            raise TypeError("method_id must be a string")
        try:
            return self._methods[method_id]
        except KeyError as exc:
            raise KeyError(
                f"unknown calculation method {method_id!r}; available={self.ids}"
            ) from exc
