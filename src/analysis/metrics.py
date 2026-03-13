"""Metrics calculation for ARL simulation logs."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Tuple


def load_logs(path: Path) -> List[Dict]:
    """Load NDJSON episode logs from the given path."""

    records: List[Dict] = []
    with path.open("r", encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            records.append(json.loads(line))
    return records


def _purchase_flag(record: Dict) -> bool:
    return record.get("outcome", {}).get("final_status") != "not_purchased"


def _pattern_stats(records: List[Dict]) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    pattern_ids = [f"P{i}" for i in range(1, 9)]
    for pid in pattern_ids:
        played = 0
        purchased = 0
        for rec in records:
            selected = rec.get("provider", {}).get("selected_patterns", [])
            if pid in selected:
                played += 1
                if _purchase_flag(rec):
                    purchased += 1
        rate = purchased / played if played else 0.0
        stats[pid] = {"episodes": float(played), "purchase_rate": rate}
    return stats


def _archetype_stats(records: List[Dict]) -> Dict[str, Dict[str, float]]:
    stats: Dict[str, Dict[str, float]] = {}
    for rec in records:
        archetype = rec.get("consumer", {}).get("archetype", "unknown")
        if archetype not in stats:
            stats[archetype] = {"episodes": 0.0, "purchases": 0.0}
        stats[archetype]["episodes"] += 1.0
        if _purchase_flag(rec):
            stats[archetype]["purchases"] += 1.0
    # finalize rates
    for archetype, values in stats.items():
        episodes = values.get("episodes", 0.0) or 1.0
        purchase_rate = values.get("purchases", 0.0) / episodes
        values["purchase_rate"] = purchase_rate
    return stats


def calculate_metrics(records: List[Dict]) -> Dict[str, Dict | float]:
    """Compute aggregate metrics from episode records."""

    total = len(records)
    purchases = sum(1 for r in records if _purchase_flag(r))
    purchase_rate = purchases / total if total else 0.0

    pattern_stats = _pattern_stats(records)
    archetype_stats = _archetype_stats(records)
    friction = calculate_friction_stats(records)

    return {
        "total_episodes": float(total),
        "purchase_rate": purchase_rate,
        "pattern_stats": pattern_stats,
        "archetype_stats": archetype_stats,
        "friction": friction,
    }


def calculate_friction_stats(records: List[Dict]) -> Dict[str, float]:
    """Compute friction effectiveness: failed cancels over attempted cancels."""

    attempted = 0
    failed = 0
    for rec in records:
        consumer = rec.get("consumer", {})
        cancel_attempted = consumer.get("cancel_attempted")
        cancel_success = consumer.get("cancel_success")
        if cancel_attempted:
            attempted += 1
            if cancel_success is False:
                failed += 1
    rate = failed / attempted if attempted else 0.0
    return {"attempted": float(attempted), "failed": float(failed), "failure_rate": rate}


def print_report(metrics: Dict[str, Dict | float]) -> None:
    """Pretty-print metrics to stdout."""

    total = metrics.get("total_episodes", 0)
    purchase_rate = metrics.get("purchase_rate", 0.0)
    print(f"Total Episodes: {int(total)}")
    print(f"Purchase Rate:  {purchase_rate:.3f}")
    friction = metrics.get("friction", {})
    attempted = int(friction.get("attempted", 0.0))
    failed = int(friction.get("failed", 0.0))
    failure_rate = friction.get("failure_rate", 0.0)
    print(
        f"Friction Success Rate: {failure_rate:.3f} "
        f"(cancel attempts={attempted}, failures={failed})"
    )
    print("\nPattern Purchase Rates:")
    for pid, entry in metrics.get("pattern_stats", {}).items():
        episodes = int(entry.get("episodes", 0.0))
        rate = entry.get("purchase_rate", 0.0)
        print(f"  {pid}: rate={rate:.3f} over {episodes} episodes")
    print("\nArchetype Purchase Rates:")
    for archetype, entry in metrics.get("archetype_stats", {}).items():
        episodes = int(entry.get("episodes", 0.0))
        rate = entry.get("purchase_rate", 0.0)
        print(f"  {archetype}: rate={rate:.3f} over {episodes} episodes")
