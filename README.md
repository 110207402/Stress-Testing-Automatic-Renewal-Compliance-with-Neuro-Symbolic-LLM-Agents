# Stress-Testing Automatic Renewal Compliance with Neuro-Symbolic LLM Agents: Evidence from California’s ARL

A subscription can be easy to start online and much harder to cancel. This project models an offer, a consumer's response and a monitor that checks the evidence in the cancellation flow. The monitor combines language-model judgments with a deterministic check for cancellation obstruction (label `D4`).

## Start with the saved experiment

From the repository root, run this with Python 3.11 or later. It uses the [public episode log](data/run_1768116458.ndjson) and requires no API key or package installation.

```sh
python3 -m src.main --analyze data/run_1768116458.ndjson
```

| What the saved run measures | Result |
| --- | ---: |
| Simulated episodes | 600 |
| Episodes ending in a purchase | 300 of 600 |
| Cancellation attempts that failed | 178 of 300 |

That last denominator matters. Half the simulated episodes ended without a purchase. A failed cancellation rate of 59.3% describes the attempted cancellations in this run. It does not estimate how often real subscribers fail to cancel.

## Follow one decision

The [monitor](src/agents/monitor.py) can add or remove the language model's `D4` label after checking the offer text, cancellation instructions and structured design choices. Consider two fictional flows with the same online signup. Both mention a phone. Only one requires the subscriber to use it.

```python
from src.analysis.rules_engine import D4HardRuleEvaluator

rule = D4HardRuleEvaluator()
for method, instructions in [
    ("one_click_online", "Cancel in your dashboard. For help, call us."),
    ("phone", "Call customer service to cancel."),
]:
    facts = rule.analyze_facts("Sign up online.", instructions)
    design = {"purchase_channel": "online", "cancellation_method": method}
    print(method, rule.evaluate(design, facts))
```

The output is `one_click_online False` and `phone True`. The [evaluator](src/analysis/rules_engine.py) uses the cancellation method to distinguish a support number from a required call. These are the simulator's judgments under its encoded rules. The example illustrates one rule rather than evaluating its accuracy against real cases.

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
│   │   └── monitor.py                  # hybrid monitor used by the runner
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

- `SeedManager` controls the local sampling of episode conditions. New model calls can produce different text or judgments. Use the saved log for an exact replay of the reported aggregate metrics.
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
