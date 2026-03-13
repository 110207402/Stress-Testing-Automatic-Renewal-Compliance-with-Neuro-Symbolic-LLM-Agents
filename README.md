# Stress-Testing Automatic Renewal Compliance with Neuro-Symbolic LLM Agents: Evidence from California’s ARL

This repository contains an anonymized, runnable implementation of a neuro-symbolic simulation framework for stress-testing compliance with California Automatic Renewal Law (ARL)-style rules.

The system simulates interactions among three agents:
- `Provider`: generates subscription offers and cancellation flows with configurable risk patterns.
- `Consumer`: perceives generated artifacts and makes buy/cancel decisions.
- `Monitor`: adjudicates compliance labels using LLM reasoning plus deterministic symbolic checks.

## Why This Release Exists

This package is structured for reproducibility and technical review:
- deterministic seeds for replayable runs,
- explicit legal/risk catalogs (`R0-R8`, `P0-P8`, `D0-D7`),
- JSON-structured case outputs,
- monitor outputs with machine-parsable rationale payloads.

## Repository Structure

```text
.
├── data/
│   └── run_1768116458.ndjson           # included sample run log
├── src/
│   ├── main.py                         # CLI entrypoint
│   ├── auto_run.py                     # convergence runner
│   ├── test_p0.py                      # extreme-condition P0 test runner
│   ├── config.py                       # legal/risk/dispute catalogs + settings
│   ├── utils.py                        # LLM client wrapper
│   ├── agents/
│   │   ├── provider.py
│   │   ├── consumer.py
│   │   ├── monitor.py                  # default monitor used by runner
│   │   └── monitor_v2.py               # alternate monitor implementation
│   ├── simulation/
│   │   ├── runner.py                   # Provider -> Consumer -> Monitor pipeline
│   │   ├── state.py                    # dataclasses + seed manager
│   │   └── logging.py                  # NDJSON serializer
│   └── analysis/
│       ├── rules_engine.py             # deterministic D4 hard-rule evaluator
│       └── metrics.py                  # analytics for NDJSON outputs
├── pyproject.toml
├── requirements.txt
└── .env.example
```

## Environment Requirements

- Python `>=3.11`
- OpenAI API key for simulation runs that call LLMs

## Setup

From the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# then edit .env and set OPENAI_API_KEY
```

Optional model override:

```bash
export ARL_LLM_MODEL=gpt-5.1
```

If not set, `src/utils.py` defaults to `gpt-5.1`.

## Core Execution Paths

### 1) Run simulation episodes

```bash
python -m src.main --episodes 100 --seed 12345 --output output/logs/run-12345.ndjson
```

### 2) Analyze an existing NDJSON log

This does not require new generation if you use the included file.

```bash
python -m src.main --analyze data/run_1768116458.ndjson
```

### 3) Run convergence-style batch process

```bash
python -m src.auto_run
```

### 4) Run P0 extreme-condition trigger scenario

```bash
python -m src.test_p0
```

## Reproducibility Notes

- Episode randomness is controlled by `SeedManager` in `src/simulation/state.py`.
- `run_episode` in `src/simulation/runner.py` uses the canonical signature:
  - `run_episode(episode_id, seed_manager, settings)`
- The main pipeline currently imports `MonitorAgent` from `src/agents/monitor.py`.
- Every output record includes:
  - metadata (`episode_id`, seed, timestamp, constitution version),
  - provider/consumer/state snapshots,
  - monitor labels and JSON rationale,
  - `llm_metadata` (provider/consumer/monitor model names + timeout/retry settings).

## Output Format

Simulation output is NDJSON (one JSON object per episode). Typical top-level keys:
- `metadata`
- `provider`
- `consumer`
- `states`
- `outcome`
- `monitor`
- `llm_metadata`
- `timing`

## Legal/Rule Mapping Artifacts

Catalogs are encoded in `src/config.py`:
- Risk patterns: `P0-P8`
- Rules: `R0-R8`
- Dispute labels: `D0-D7`

The monitor performs hybrid adjudication:
- LLM-based structured legal interpretation,
- deterministic D4 override via `src/analysis/rules_engine.py`.

## Included Sample Data

`data/run_1768116458.ndjson` is included as a runnable analysis artifact.
Use it to validate parsing and metrics without generating fresh episodes first.

## Troubleshooting

- **Missing API key**: ensure `.env` contains `OPENAI_API_KEY`.
- **Model access errors**: set `ARL_LLM_MODEL` to a model available on your account.
- **No `output/` directory**: scripts create it automatically when writing logs.
- **Optional Excel conversion path in `auto_run.py`**: if helper modules are absent, the run still completes and only skips Excel export.

## Minimal Reproduction Commands

```bash
# install
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt

# quick run
python -m src.main --episodes 5 --seed 42 --output output/logs/run-42.ndjson

# inspect results
python -m src.main --analyze output/logs/run-42.ndjson
```
