"""Preset loader — reads the named-preset YAML source.
"""
from pathlib import Path
from typing import Any, Dict

import yaml

from rag_backend.config.paths import PRESETS_FILE


def load_preset(preset_name: str, presets_file: Path = PRESETS_FILE) -> Dict[str, Any]:
    """Read one named preset from the YAML source into its displacement tree.

    Args:
        preset_name: the key under `presets:` in the YAML file.
        presets_file: the YAML source path. Defaults to the composed
            `config.paths.PRESETS_FILE`; injectable for testing.

    Returns:
        The preset's raw displacement tree — a nested `slot -> value`
        dict, exactly as written in YAML. Not merged, not validated
        against any config type; that is the engine's and the invoke
        boundary's job.

    Raises:
        FileNotFoundError: if the YAML source does not exist.
        ValueError: if `preset_name` is not defined in the file.
    """
    if not presets_file.exists():
        raise FileNotFoundError(
            f"Preset file missing at {presets_file}. "
            f"Create it or invoke without a preset."
        )

    with open(presets_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}

    presets = data.get("presets", {})
    if preset_name not in presets:
        available = sorted(presets.keys())
        raise ValueError(
            f"Preset '{preset_name}' not found. Available: {available}"
        )

    # A preset with no body (`<name>:` and nothing under it) displaces
    # nothing — return an empty tree, not None.
    return presets[preset_name] or {}