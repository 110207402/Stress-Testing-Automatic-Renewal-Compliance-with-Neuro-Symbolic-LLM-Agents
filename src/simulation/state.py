"""State models and seed management for the ARL dark pattern simulation.

Ground Truth lives here (math layer). Perceived State is produced by the neural
layer, but both are stored together for logging and replay. The seed manager
ensures deterministic runs across episodes.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple

try:
    import numpy as np
except ModuleNotFoundError:  # pragma: no cover - numpy is optional but recommended
    np = None  # type: ignore


@dataclass
class ProviderSnapshot:
    """Ground Truth view of the provider at a point in time."""

    compliance_score: float
    friction_preference: float
    selected_patterns: List[str]
    offer_text: Optional[str] = None
    cancellation_instructions: Optional[str] = None


@dataclass
class ConsumerSnapshot:
    """Represents consumer traits and derived perceptions."""

    archetype: str
    attention: float
    inertia: float
    perceived_risk: Optional[float] = None
    buy_decision: Optional[bool] = None
    renewal_decision: Optional[bool] = None
    cancel_attempted: Optional[bool] = None
    cancel_success: Optional[bool] = None


@dataclass
class MonitorOutcome:
    """Verdict produced by the Monitor agent."""

    is_dispute: Optional[bool] = None
    label: Optional[str] = None
    rationale: Optional[str] = None


@dataclass
class StateSnapshots:
    """Captures Ground Truth and Perceived State per episode."""

    ground: Dict[str, Dict[str, float | str | bool | None]] = field(default_factory=dict)
    perceived: Dict[str, Dict[str, float | str | bool | None]] = field(default_factory=dict)
    updated_by: Dict[str, str] = field(default_factory=dict)  # phase -> "math" or "neural"


@dataclass
class EpisodeMetadata:
    """Metadata tracked for each episode."""

    episode_id: int
    seed: int
    constitution_version: str
    timestamp: datetime = field(default_factory=lambda: datetime.now(timezone.utc))


@dataclass
class EpisodeRecord:
    """Container for all episode-level data before serialization."""

    metadata: EpisodeMetadata
    provider: ProviderSnapshot
    consumer: ConsumerSnapshot
    states: StateSnapshots
    outcome: Dict[str, float | str | bool | None] = field(default_factory=dict)
    monitor: MonitorOutcome = field(default_factory=MonitorOutcome)
    llm_metadata: Dict[str, float | str | bool | None] = field(default_factory=dict)
    timing: Dict[str, float] = field(default_factory=dict)


class SeedManager:
    """Deterministic seed management for run-level and episode-level RNGs."""

    def __init__(self, base_seed: int) -> None:
        self.base_seed = base_seed
        self._run_rng = random.Random(base_seed)
        self._numpy_rng = np.random.default_rng(base_seed) if np is not None else None

    def episode_seed(self, episode_index: int) -> int:
        """Derive a deterministic episode seed from the run seed and index."""

        # Simple, reproducible derivation to avoid collisions
        return self.base_seed + episode_index * 31

    def episode_rngs(self, episode_index: int) -> Tuple[random.Random, Optional["np.random.Generator"]]:
        """Provide RNGs for a specific episode."""

        episode_seed = self.episode_seed(episode_index)
        py_rng = random.Random(episode_seed)
        np_rng = np.random.default_rng(episode_seed) if np is not None else None
        return py_rng, np_rng

    def run_rngs(self) -> Tuple[random.Random, Optional["np.random.Generator"]]:
        """Provide run-level RNGs (useful for non-episode scoped randomness)."""

        return self._run_rng, self._numpy_rng
