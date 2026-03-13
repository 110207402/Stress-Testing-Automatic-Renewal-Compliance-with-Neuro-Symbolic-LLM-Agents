"""Episode runner orchestrating Provider → Consumer → Monitor."""

from __future__ import annotations

import random
from typing import List, Tuple

from src.agents.consumer import ConsumerAgent
from src.agents.monitor import MonitorAgent
from src.agents.provider import ProviderAgent
from src.config import (
    SimulationSettings, 
    default_risk_patterns, 
    default_rules, 
    default_dispute_labels,
    load_settings
)
from src.simulation.state import (
    ConsumerSnapshot,
    EpisodeMetadata,
    EpisodeRecord,
    MonitorOutcome,
    ProviderSnapshot,
    SeedManager,
    StateSnapshots,
)


ARCHETYPES: List[str] = ["Passerby", "Student", "Expert"]


def _sample_consumer_traits(rng: random.Random) -> Tuple[str, float, float]:
    archetype = rng.choice(ARCHETYPES)
    
    # Sample trait ranges by archetype.
    if archetype == "Passerby":
        # Passerby: lower attention, medium-high inertia.
        attention = rng.uniform(0.1, 0.5)
        inertia = rng.uniform(0.3, 0.9)
    elif archetype == "Student":
        # Student: medium attention, lower inertia.
        attention = rng.uniform(0.3, 0.8)
        inertia = rng.uniform(0.1, 0.6)
    else:  # Expert
        # Expert: higher attention, very low inertia.
        attention = rng.uniform(0.6, 1.0)
        inertia = rng.uniform(0.0, 0.3)
        
    return archetype, attention, inertia


def run_episode(
    episode_id: int,
    seed_manager: SeedManager,
    settings: SimulationSettings | None = None,
) -> EpisodeRecord:
    """Execute a single episode and return its record."""

    settings = settings or load_settings()
    py_rng, _ = seed_manager.episode_rngs(episode_id)

    # Load shared world catalogs so all agents use the exact same definitions.
    risk_patterns_catalog = default_risk_patterns()
    rules_catalog = default_rules()
    disputes_catalog = default_dispute_labels()

    # 1) Provider generates offer and cancellation artifacts.
    compliance_score = py_rng.uniform(0.0, 1.0)
    friction_preference = py_rng.uniform(0.0, 5.0)
    
    provider = ProviderAgent.from_defaults(
        compliance_score=compliance_score,
        friction_preference=friction_preference,
        rng=py_rng,
        patterns=risk_patterns_catalog,
    )
    provider_snapshot: ProviderSnapshot = provider.run()

    # 2) Consumer perceives and decides.
    archetype, attention, inertia = _sample_consumer_traits(py_rng)
    consumer = ConsumerAgent.from_defaults(
        archetype=archetype,
        attention=attention,
        inertia=inertia,
        rng=py_rng,
        patterns_catalog=risk_patterns_catalog,
    )
    consumer_snapshot: ConsumerSnapshot = consumer.perceive_contract(provider_snapshot)

    # If purchased, attempt cancellation.
    if consumer_snapshot.buy_decision:
        consumer_snapshot = consumer.attempt_cancel(consumer_snapshot, provider_snapshot)

    # 3) Build outcome fields.
    final_status = "not_purchased"
    if consumer_snapshot.buy_decision:
        final_status = "active"
        if consumer_snapshot.cancel_success:
            final_status = "canceled"
        elif consumer_snapshot.cancel_attempted and not consumer_snapshot.cancel_success:
            final_status = "active"

    outcome = {
        "purchase": bool(consumer_snapshot.buy_decision),
        "renewal": consumer_snapshot.renewal_decision,
        "charge_noticed": None,
        "final_status": final_status,
    }

    # 4) Build state snapshots.
    states = StateSnapshots(
        ground={
            "action": {
                "selected_patterns": provider_snapshot.selected_patterns,
                "friction_preference": provider_snapshot.friction_preference,
            }
        },
        perceived={
            "perception": {
                "perceived_risk": consumer_snapshot.perceived_risk,
            },
            "decision": {
                "buy_decision": consumer_snapshot.buy_decision,
                "cancel_attempted": consumer_snapshot.cancel_attempted,
                "cancel_success": consumer_snapshot.cancel_success,
            },
        },
        updated_by={
            "action": "math",
            "perception": "neural",
            "decision": "math",
            "outcome": "math",
        },
    )

    # 5) Monitor adjudicates the case.
    case_file = {
        "provider": {
            "offer_text": provider_snapshot.offer_text,
            "cancellation_instructions": provider_snapshot.cancellation_instructions,
            "selected_patterns": provider_snapshot.selected_patterns,
        },
        "consumer": {
            "archetype": consumer_snapshot.archetype,
            "buy_decision": consumer_snapshot.buy_decision,
        }
    }
    
    # Pass catalogs explicitly to keep legal context aligned with the run.
    monitor = MonitorAgent(
        rules=rules_catalog,
        dispute_labels=disputes_catalog,
        patterns=risk_patterns_catalog
    )
    monitor_outcome: MonitorOutcome = monitor.adjudicate(case_file)

    # 6) Build episode record.
    record = EpisodeRecord(
        metadata=EpisodeMetadata(
            episode_id=episode_id,
            seed=seed_manager.episode_seed(episode_id),
            constitution_version=settings.constitution_version,
        ),
        provider=provider_snapshot,
        consumer=consumer_snapshot,
        states=states,
        outcome=outcome,
        monitor=monitor_outcome,
        llm_metadata={
            "provider_model": provider.llm.model,
            "consumer_model": consumer.llm.model,
            "monitor_model": monitor.llm.model,
            "llm_timeout_seconds": float(settings.llm_timeout_seconds),
            "llm_retry_limit": float(settings.llm_retry_limit),
        },
        timing={},
    )

    return record
