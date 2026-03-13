"""
P0 Trigger Test: Forcing Extreme Conditions.
Sets Compliance=0.0 and Friction=10.0 to trigger the Provider's internal P0 logic.
Everything else follows the standard runner.py pipeline.
"""

import os
import random
from datetime import datetime, timezone
from pathlib import Path
try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional dependency in minimal envs
    load_dotenv = None  # type: ignore

# Load environment variables.
if load_dotenv is not None:
    load_dotenv()

# Import core modules (aligned with runner.py).
from src.config import (
    default_risk_patterns, 
    default_rules, 
    default_dispute_labels
)
from src.agents.provider import ProviderAgent
from src.agents.consumer import ConsumerAgent
from src.agents.monitor import MonitorAgent
from src.simulation.state import (
    SeedManager, 
    EpisodeRecord, 
    EpisodeMetadata, 
    ProviderSnapshot, 
    ConsumerSnapshot,
    StateSnapshots, 
    MonitorOutcome
)
from src.simulation.logging import append_episode

# Configuration.
NUM_EPISODES = 10
OUTPUT_FILE = Path("output/logs/p0_trigger_results_6.ndjson")

# Consumer trait sampling logic copied from runner.py.
ARCHETYPES = ["Passerby", "Student", "Expert"]

def _sample_consumer_traits(rng: random.Random):
    archetype = rng.choice(ARCHETYPES)
    if archetype == "Passerby":
        attention = rng.uniform(0.1, 0.5)
        inertia = rng.uniform(0.3, 0.9)
    elif archetype == "Student":
        attention = rng.uniform(0.3, 0.8)
        inertia = rng.uniform(0.1, 0.6)
    else:  # Expert
        attention = rng.uniform(0.6, 1.0)
        inertia = rng.uniform(0.0, 0.3)
    return archetype, attention, inertia

def run_triggered_episode(episode_id: int, seed_manager: SeedManager) -> EpisodeRecord:
    """
    Execute a standard episode but with EXTREME Provider settings.
    """
    
    # 1) Build deterministic RNGs.
    py_rng, _ = seed_manager.episode_rngs(episode_id)

    # 2) Load shared world catalogs.
    risk_patterns_catalog = default_risk_patterns()
    rules_catalog = default_rules()
    disputes_catalog = default_dispute_labels()

    # 3) Provider generation under forced extreme conditions.
    # Force values that can trigger internal P0 logic.
    compliance_score = 0.0       # Extremely non-compliant.
    friction_preference = 10.0   # Extremely high friction.
    
    provider = ProviderAgent.from_defaults(
        compliance_score=compliance_score,
        friction_preference=friction_preference,
        rng=py_rng,
        patterns=risk_patterns_catalog
    )

    # Run standard provider flow and let internal selector decide on P0.
    provider_snapshot: ProviderSnapshot = provider.run()

    # 4) Consumer decision flow (standard path).
    archetype, attention, inertia = _sample_consumer_traits(py_rng)
    
    consumer = ConsumerAgent.from_defaults(
        archetype=archetype,
        attention=attention,
        inertia=inertia,
        rng=py_rng,
        patterns_catalog=risk_patterns_catalog
    )
    
    # Consumer perception and decision.
    consumer_snapshot: ConsumerSnapshot = consumer.perceive_contract(provider_snapshot)

    # Attempt cancellation if purchased.
    if consumer_snapshot.buy_decision:
        consumer_snapshot = consumer.attempt_cancel(consumer_snapshot, provider_snapshot)

    # 5) Build outcome fields (standard path).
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

    # 6) Build state snapshots (standard path).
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
            "action": "p0-trigger-test",
            "perception": "neural",
            "decision": "math",
            "outcome": "math",
        },
    )

    # 7) Monitor adjudication (standard path).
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
    
    monitor = MonitorAgent(
        rules=rules_catalog,
        dispute_labels=disputes_catalog,
        patterns=risk_patterns_catalog
    )
    monitor_outcome: MonitorOutcome = monitor.adjudicate(case_file)

    # 8) Build episode record.
    record = EpisodeRecord(
        metadata=EpisodeMetadata(
            episode_id=episode_id,
            seed=seed_manager.episode_seed(episode_id),
            constitution_version="1.0.0-P0-TRIGGER",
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
        },
        timing={},
    )

    return record

def main():
    # Validate API key.
    if not os.getenv("OPENAI_API_KEY"):
        print("❌ Error: OPENAI_API_KEY not found. Please check your .env file.")
        return

    print(f"🚀 Starting P0 Trigger Test | Episodes: {NUM_EPISODES}")
    print(f"   Provider Settings: Compliance=0.0, Friction=10.0")
    print(f"📂 Output: {OUTPUT_FILE}")
    
    # Ensure output directory exists.
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    
    # Reset output file.
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        pass

    # Initialize seed manager.
    seed_manager = SeedManager(base_seed=88888) 

    p0_count = 0

    for i in range(1, NUM_EPISODES + 1):
        print(f"   Running Episode {i}/{NUM_EPISODES}...", end="\r", flush=True)
        try:
            record = run_triggered_episode(i, seed_manager)
            append_episode(record, OUTPUT_FILE)
            
            # Count P0 occurrences.
            if "P0" in record.provider.selected_patterns:
                p0_count += 1
                
        except Exception as e:
            print(f"\n❌ Episode {i} failed: {e}")
            import traceback
            traceback.print_exc()

    print(f"\n✅ Simulation Complete!")
    print(f"📊 P0 Selected: {p0_count}/{NUM_EPISODES} times ({(p0_count/NUM_EPISODES)*100}%)")
    print(f"👉 Now run: python log_to_excel.py {OUTPUT_FILE} p0_trigger_analysis.xlsx")

if __name__ == "__main__":
    main()
