# tokbench

Zero-dependency mixed-load benchmark and live TUI monitor for OpenAI-compatible LLM servers (`vLLM`, `SGLang`, `llama.cpp`, `TensorRT-LLM`, `Ollama`, etc.). Requires Python 3.10+ (stdlib only).

Drives deterministic mixed traffic (`Chat`, multi-turn prefix-reusing `Code`, heavy `Docs` prefills, and `Long` decode streams) with live decode/prefill throughput, per-lane status, stall tracking, JSON/HTML artifacts, and side-by-side `compare`.

## Install

Download `tokbench.pyz` from [Releases](https://github.com/FujitsuPolycom/tokbench/releases) or run from source:

```bash
curl -LO https://github.com/FujitsuPolycom/tokbench/releases/latest/download/tokbench.pyz
python3 tokbench.pyz
```

## Usage

```bash
# Interactive TUI menu
python3 tokbench.pyz

# Run default mixed-c32 scenario against an endpoint
python3 tokbench.pyz http://127.0.0.1:8000

# Override scenario, concurrency, duration, and label
python3 tokbench.pyz host:8000 --scenario realistic-prod -c 16 -d 2m --label "vllm"

# 6-stage diagnostic suite (C=4 chat, C=32 decode, prefix reuse, prefill storm, mixed, KV pressure)
python3 tokbench.pyz host:8000 --scenario full-diagnostic --label "main"

# List all built-in scenarios
python3 tokbench.pyz scenarios

# Compare against a baseline right after a run (optional CI exit-code gate)
python3 tokbench.pyz host:8000 --baseline tokbench-runs/main.json --fail-on-regression 5%

# Compare two runs (terminal, HTML report, or Markdown table)
python3 tokbench.pyz compare tokbench-runs/a.json tokbench-runs/b.json --html diff.html
python3 tokbench.pyz compare tokbench-runs/a.json tokbench-runs/b.json --markdown --fail-on-regression 5%

# Re-display a saved run
python3 tokbench.pyz inspect tokbench-runs/a.json
```

Common flags: `--menu`, `-c N`, `-d 90s|2m`, `--repeats N`, `--discard-first`, `--checkpoint 1m`, `--mode open-loop --rps 5.0`, `--rps-stages 2,4,6,8`, `--model ID`, `--api-key KEY`, `--hardware TEXT`, `--notes TEXT`, `--extra-body '{...}'`, `--no-tui`, `--no-save`.

## Build & Test

```bash
python3 build_pyz.py
python3 -m unittest discover -s tests -v
```

MIT License.
