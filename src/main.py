"""CLI entrypoint for running ARL dark pattern simulations."""

from __future__ import annotations

import argparse
from pathlib import Path

try:
    from dotenv import load_dotenv
except ModuleNotFoundError:  # pragma: no cover - optional dependency in minimal envs
    load_dotenv = None  # type: ignore

if load_dotenv is not None:
    load_dotenv()

from src.config import load_settings
from src.simulation.logging import append_episode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ARL dark pattern simulations.")
    parser.add_argument("--episodes", type=int, default=None, help="Number of episodes to run.")
    parser.add_argument("--seed", type=int, default=None, help="Base seed for reproducibility.")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Path to NDJSON log file (e.g., output/logs/run-12345.ndjson).",
    )
    parser.add_argument(
        "--analyze",
        type=Path,
        default=None,
        help="If provided, load the given NDJSON log file and print metrics instead of running simulation.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    
    # Mode 1: Analyze an existing log file.
    if args.analyze:
        from src.analysis.metrics import calculate_metrics, load_logs, print_report
        print(f"Loading logs from: {args.analyze}")
        records = load_logs(args.analyze)
        metrics = calculate_metrics(records)
        print_report(metrics)
        return

    # Mode 2: Run simulation episodes.
    settings_overrides = {}
    if args.seed is not None:
        settings_overrides["default_seed"] = args.seed
    if args.episodes is not None:
        settings_overrides["default_episode_count"] = args.episodes

    settings = load_settings(settings_overrides if settings_overrides else None)
    
    output_path = args.output or Path(f"output/logs/run-{settings.default_seed}.ndjson")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Import runtime components lazily so --analyze mode does not require LLM deps.
    from src.simulation.runner import run_episode
    from src.simulation.state import SeedManager

    seed_manager = SeedManager(settings.default_seed)
    episode_count = settings.default_episode_count

    print(f"Starting Simulation | Seed: {settings.default_seed} | Episodes: {episode_count}")
    print(f"Output File: {output_path}")

    for episode_id in range(1, episode_count + 1):
        print(f"   Running Episode {episode_id}/{episode_count}...", end="\r", flush=True)
        
        record = run_episode(episode_id, seed_manager, settings=settings)
        append_episode(record, output_path)

    print(f"\nSimulation Complete! Data saved to {output_path}")


if __name__ == "__main__":
    main()
