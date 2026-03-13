"""
Automatic Simulation Runner with Convergence Stopping Rules.
Designed for 1000-episode target with early stopping checks every 100 episodes.
"""

import json
import time
import pandas as pd
import numpy as np
from pathlib import Path
from typing import List, Dict, Any

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional dependency in minimal envs
    load_dotenv = None  # type: ignore

if load_dotenv is not None:
    load_dotenv()

# Import simulation core
from src.config import load_settings
from src.simulation.runner import run_episode
from src.simulation.state import SeedManager, EpisodeRecord
from src.simulation.logging import append_episode

# === CONFIGURATION ===
BATCH_SIZE = 100
MAX_EPISODES = 1000
OUTPUT_DIR = Path("output/convergence_run")
OUTPUT_LOG = OUTPUT_DIR / f"run_{int(time.time())}.ndjson"

# Stopping Thresholds
THRESH_PREVALENCE = 0.02      # ±2%
THRESH_CONDITIONAL = 0.03     # ±3% (P(D7|D4))
THRESH_PS_RATIO = 0.03        # ±0.03

# Ensure output directory exists
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

class MetricCalculator:
    """Helper to parse records and calculate specific convergence metrics."""
    
    @staticmethod
    def classify_nature(label: str, flags: dict, evidence: dict) -> str:
        """Determines if a violation is Primary or Secondary based on strict logic."""
        if label == "D0": return "Primary"
        if label == "D1":
            # Primary if specific price quotes found (Visual Obscurity)
            if evidence.get("price_renewal_quotes") and len(evidence["price_renewal_quotes"]) > 0:
                return "Primary"
            return "Secondary"
        if label == "D2": return "Secondary"
        if label == "D3":
            if flags.get("explicit_no_acknowledgement"): return "Primary"
            return "Secondary"
        if label == "D4": return "Primary"
        if label == "D5": return "Secondary" # Unconditional Secondary per latest rule
        if label == "D6":
            if evidence.get("notice_quotes") and len(evidence["notice_quotes"]) > 0:
                return "Primary"
            return "Secondary"
        if label == "D7": return "Primary"
        return "Unknown"

    @staticmethod
    def compute(records: List[EpisodeRecord]) -> Dict[str, Any]:
        """Calculates all 3 key metrics for the current set of records."""
        
        total_episodes = len(records)
        if total_episodes == 0:
            return {"total_episodes": 0} # Prevent KeyError if empty

        # 1. Parse all labels and natures
        all_labels = []
        d4_count = 0
        d7_given_d4_count = 0
        primary_count = 0
        secondary_count = 0

        for record in records:
            # Parse Monitor Rationale JSON
            try:
                # Handle cases where rationale is already dict or string
                raw_rationale = record.monitor.rationale
                if isinstance(raw_rationale, str):
                    rationale_data = json.loads(raw_rationale)
                else:
                    rationale_data = raw_rationale or {}
            except:
                rationale_data = {}

            # Parse Labels
            label_str = record.monitor.label or ""
            labels = [l.strip() for l in label_str.split(",") if l.strip()]
            all_labels.extend(labels)

            # Check for P(D7 | D4)
            if "D4" in labels:
                d4_count += 1
                if "D7" in labels:
                    d7_given_d4_count += 1
            
            # Check Primary/Secondary Ratio
            evidence = rationale_data.get("evidence", {})
            flags = rationale_data.get("textual_flags", {})
            
            for label in labels:
                nature = MetricCalculator.classify_nature(label, flags, evidence)
                if nature == "Primary":
                    primary_count += 1
                elif nature == "Secondary":
                    secondary_count += 1

        # Metric 1: Prevalence per Dx
        prevalence = {}
        for d in [f"D{i}" for i in range(8)]: # D0-D7
            count = all_labels.count(d)
            prevalence[d] = count / total_episodes

        # Metric 2: Conditional P(D7 | D4)
        p_d7_d4 = (d7_given_d4_count / d4_count) if d4_count > 0 else 0.0

        # Metric 3: PS Ratio
        ps_ratio = (primary_count / secondary_count) if secondary_count > 0 else 0.0

        return {
            "prevalence": prevalence,
            "p_d7_d4": p_d7_d4,
            "ps_ratio": ps_ratio,
            "total_episodes": total_episodes
        }

def check_convergence(prev_metrics: dict, curr_metrics: dict) -> bool:
    """Compares two metric snapshots and returns True if all conditions met."""
    
    print("\n--- Convergence Check ---")
    
    # 1. Prevalence Check (All Di < ±2%)
    prev_prev = prev_metrics["prevalence"]
    curr_prev = curr_metrics["prevalence"]
    max_diff = 0.0
    violating_d = None
    
    for d in prev_prev:
        diff = abs(curr_prev[d] - prev_prev[d])
        if diff > max_diff:
            max_diff = diff
            violating_d = d
    
    status_1 = "✅" if max_diff < THRESH_PREVALENCE else "❌"
    print(f"1. Max Prevalence Diff ({violating_d}): {max_diff:.4f} (Limit: {THRESH_PREVALENCE}) {status_1}")

    # 2. Conditional Prevalence Check (P(D7|D4) < ±3%)
    diff_cond = abs(curr_metrics["p_d7_d4"] - prev_metrics["p_d7_d4"])
    status_2 = "✅" if diff_cond < THRESH_CONDITIONAL else "❌"
    print(f"2. P(D7|D4) Diff: {diff_cond:.4f} (Limit: {THRESH_CONDITIONAL}) {status_2}")

    # 3. PS Ratio Check (Ratio < ±0.03)
    diff_ps = abs(curr_metrics["ps_ratio"] - prev_metrics["ps_ratio"])
    status_3 = "✅" if diff_ps < THRESH_PS_RATIO else "❌"
    print(f"3. PS Ratio Diff: {diff_ps:.4f} (Limit: {THRESH_PS_RATIO}) {status_3}")

    return (max_diff < THRESH_PREVALENCE) and \
           (diff_cond < THRESH_CONDITIONAL) and \
           (diff_ps < THRESH_PS_RATIO)

def main():
    print(f"🚀 Starting Convergence Run -> Target: {MAX_EPISODES}")
    print(f"💾 Logging to: {OUTPUT_LOG}")
    
    settings = load_settings()
    seed_manager = SeedManager(settings.default_seed)
    
    all_records = []
    prev_metrics = None
    
    num_batches = MAX_EPISODES // BATCH_SIZE
    
    for b in range(num_batches):
        batch_id = b + 1
        start_ep = b * BATCH_SIZE + 1
        end_ep = (b + 1) * BATCH_SIZE
        
        print(f"\n[Batch {batch_id}] Running Episodes {start_ep}-{end_ep}...")
        
        # --- Run Batch ---
        for i in range(start_ep, end_ep + 1):
            try:
                # Canonical call signature: run_episode(episode_id, seed_manager, settings)
                record = run_episode(i, seed_manager, settings)
                
                all_records.append(record)
                append_episode(record, OUTPUT_LOG)
                print(f"  Ep {i} complete.", end="\r")
            except Exception as e:
                print(f"\n  ⚠️ Error in Ep {i}: {e}")
        
        # [Safety Check] If batch failed completely
        if len(all_records) == 0:
            print(f"\n❌ Critical Error: No episodes completed in Batch {batch_id}. Aborting.")
            break

        print(f"\n✅ Batch {batch_id} Complete. Total Episodes: {len(all_records)}")
        
        # --- Calculate Metrics ---
        curr_metrics = MetricCalculator.compute(all_records)
        
        if curr_metrics.get("total_episodes", 0) == 0:
            print("⚠️ Metrics cannot be calculated (No Records).")
            break

        # Print Current State
        print(f"   Current Stats (N={curr_metrics['total_episodes']}):")
        print(f"   - P(D7|D4): {curr_metrics['p_d7_d4']:.2%}")
        print(f"   - PS Ratio: {curr_metrics['ps_ratio']:.3f}")
        
        # --- Check Stopping Rule (Starts from Batch 2) ---
        if prev_metrics:
            is_converged = check_convergence(prev_metrics, curr_metrics)
            if is_converged:
                print("\n🎉 CONVERGENCE ACHIEVED! Stopping Early.")
                break
            else:
                print("   Not converged yet. Continuing...")
        
        prev_metrics = curr_metrics

    print("\n🏁 Simulation Ended.")
    print(f"Total Episodes Run: {len(all_records)}")
    
    # Optional: Generate Final Excel
    if len(all_records) > 0:
        try:
            from output.logs.log_to_excel import process_log_file
            excel_path = str(OUTPUT_LOG).replace(".ndjson", ".xlsx")
            print(f"📊 Generating Excel Report: {excel_path}")
            process_log_file(str(OUTPUT_LOG), excel_path)
        except ImportError:
            print("⚠️ log_to_excel.py not found, skipping Excel generation.")

if __name__ == "__main__":
    main()
