"""Prompt loader — externalizes all LLM prompts to YAML files.

Each role (seed, research, crowd_persona, web_search, event_injector, stance)
has its own YAML file with named prompt keys (e.g. 'system', 'retry').
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import yaml

_PROMPTS_DIR = Path(__file__).parent


@lru_cache(maxsize=32)
def load_prompt(role: str, key: str) -> str:
    """Load a prompt string from a YAML file.

    Args:
        role: The prompt role (filename without extension), e.g. 'seed'.
        key: The key within the YAML file, e.g. 'system' or 'retry'.

    Returns:
        The prompt string.

    Raises:
        FileNotFoundError: If the YAML file for the role does not exist.
        KeyError: If the key is not present in the YAML file.
    """
    yaml_path = _PROMPTS_DIR / f"{role}.yaml"
    if not yaml_path.exists():
        raise FileNotFoundError(
            f"Prompt file not found: {yaml_path} (role={role!r})"
        )

    with yaml_path.open(encoding="utf-8") as f:
        data = yaml.safe_load(f)

    if key not in data:
        available = ", ".join(sorted(data.keys()))
        raise KeyError(
            f"Key {key!r} not found in {yaml_path.name}. "
            f"Available keys: {available}"
        )

    return data[key]
