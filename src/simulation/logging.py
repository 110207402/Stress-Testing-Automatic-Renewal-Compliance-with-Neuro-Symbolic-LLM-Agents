"""Logging utilities for episode records."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any, Dict

from src.simulation.state import EpisodeRecord


def episode_to_dict(record: EpisodeRecord) -> Dict[str, Any]:
    """Convert an EpisodeRecord into a JSON-serializable dict."""

    data = asdict(record)
    # Dataclass conversion leaves datetime as object; convert explicitly
    data["metadata"]["timestamp"] = record.metadata.timestamp.isoformat()
    return data


def append_episode(record: EpisodeRecord, path: Path) -> None:
    """Append a serialized episode to an NDJSON file."""

    path.parent.mkdir(parents=True, exist_ok=True)
    payload = episode_to_dict(record)
    with path.open("a", encoding="utf-8") as fp:
        fp.write(json.dumps(payload))
        fp.write("\n")
