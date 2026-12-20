"""YAML configs for the training scripts: ``--config file.yaml`` is required and is the only argument.

The YAML file holds every setting; the scripts have no defaults. Each script's settings are a pydantic model in
``flow_bed.schemas`` whose fields have no defaults (except ``PolicyConfig.no_weighting``, ``policy_term``,
``greedy`` and ``detach_previous_design``): every field must be in
the file (``null`` only for ``X | None``),
any other key is an error, and pydantic checks and converts the values by the field types. Keys may be written
``q_min`` or ``q-min``.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path
from typing import Any, TypeVar

import yaml
from pydantic import BaseModel, ConfigDict, TypeAdapter, ValidationError

T = TypeVar("T")


class ConfigError(ValueError):
    """An invalid training config."""


class ScriptConfig(BaseModel):
    """Base of the settings models: unknown keys are errors. ``config`` is set by the loader, not in the YAML."""

    model_config = ConfigDict(extra="forbid")

    config: str = ""  # path of the YAML file


def load_config(path: str | Path, schema: Any) -> Any:
    """The settings of ``path`` validated as ``schema`` (a settings model, or a union of them)."""
    with open(path) as f:
        values = yaml.safe_load(f) or {}
    if not isinstance(values, dict):
        raise ConfigError(f"{path}: expected a mapping of settings")
    values = {str(key).replace("-", "_"): value for key, value in values.items()}
    if "config" in values:
        raise ConfigError(f"{path}: 'config' is set by the loader, not a setting")
    try:
        settings = TypeAdapter(schema).validate_python({**values, "config": str(path)})
    except ValidationError as exc:
        raise ConfigError(f"{path}: {exc}") from None
    return settings


def parse_config(schema: type[T] | Any, argv: Sequence[str] | None = None, *, description: str | None = None) -> T:
    """Parse ``--config file.yaml`` (required, the only argument) and load it with ``load_config``."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--config", type=Path, required=True, help="YAML file with all settings")
    return load_config(p.parse_args(argv).config, schema)
