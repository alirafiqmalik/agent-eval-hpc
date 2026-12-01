"""Load an execution adapter from the repository's portable registry."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

REGISTRY = Path(__file__).with_name("registry.json")


def runner_class(name: str, registry: Path = REGISTRY) -> type:
    """Import a registered runner class without opening a connection."""
    runners = json.loads(registry.read_text())
    if name not in runners:
        raise ValueError(f"unknown runner: {name}")
    module, symbol = runners[name].split(":", 1)
    return getattr(importlib.import_module(module), symbol)


def load_runner(root: Path, name: str, config: Path):
    return runner_class(name, root / "src/runners/registry.json")(config)
