# `tokbench`

**Realistic, repeatable, zero-dependency mixed-load benchmarking and live TUI diagnostics for any OpenAI-compatible LLM server** (`vLLM`, `SGLang`, `llama.cpp`, `KTransformers`, `Flare`, `Ollama`, or custom endpoints).

Run a realistic mixed workload in **1–2 minutes**—or a **6-stage dev-regression gauntlet** in ~4.5 minutes—with a live parallel-lane TUI, rolling checkpoints, apples-to-apples cross-engine comparison, and zero-CDN offline HTML reports.

## Why `tokbench`?

Most quick LLM benchmarks either loop a single fixed prompt shape (`512 -> 256`), repeat `" apple"` filler (which artificially inflates speculative/MTP acceptance), rely on server-specific APIs, or take 30+ minutes.

`tokbench` is built to mirror real production serving while staying deterministic and comparable across runs, builds, and engines:

- **Zero dependencies:** Pure Python 3.10+ standard library. Run from source (`python3 tokbench.py`) or download the single-file portable [`tokbench.pyz`](https://github.com/FujitsuPolycom/tokbench/releases) executable.
- **Interactive TUI Launcher + Live Parallel-Lane Dashboard:**
  - Launch with **no flags** (`python3 tokbench.pyz`) to open an interactive scenario picker with live server probing, traffic-mix bars, plain-English scenario cards, and one-key launch.
  - Watch live **Decode/s** and **Prefill/s** (`live`, `avg`, 30s sparkline, and peak `max`), per-type active lane counters (`Chat`, `Code`, `Docs`, `Long`), live lane progress bars (distinguishing answer vs thinking tokens, prefill `FILL`, and `>250ms` `STAL` freezes), and rolling checkpoints (`1m`, `2m`, …).
- **Realistic Mixed Traffic (Seeded & Deterministic):**
  - Combines 4 concurrent user archetypes: **`Chat`** (interactive Q&A), **`Code`** (multi-turn coding agents with org-wide shared 2K tool prefixes + real assistant echo + tool schema), **`Docs`** (12K–26K heavy prefills), and **`Long`** (sustained long decode/reasoning streams), with log-skewed prompt lengths and realistic tool-execution think times.
  - Per-run cold-prompt nonces prevent accidental cross-run cache hits on live servers while preserving intra-run prefix sharing.
- **Unbiased Steady-State Accounting:**
  - `warmup -> steady-state window -> loaded cooldown drain` (keeps full concurrency `C` running while in-window requests finish so final requests aren't inflated by unloaded `C→1` ramp-down).
  - Separates **Per-User Streaming Speed (`tok/s`)** & **Median TPOT (`ms/tok`)** from **Step/Burst Cadence (`>= 1ms`)** so speculative/batched-SSE engines and 1-token/packet engines compare fairly.
  - Tracks **TTFT** (inspecting `content`, `reasoning_content`, `reasoning`, and `tool_calls`), **SLO Goodput %**, **Decode Stalls (`>100/250/500/1000ms` & % decode time stalled)**, and **time-weighted active concurrency**.
- **6-Stage `full-diagnostic` Dev-Regression Gauntlet:**
  - Tests 6 distinct serving axes in one run (`interactive-c4` → `decode-c32` → `prefix-agentic` → `prefill-storm` → `mixed-c32` → `kv-pressure`), grades each axis (`STRONG` / `OK` / `WEAK`), and supports stage-by-stage `compare` across builds or engines.
- **Auto-Detected Optional Server Telemetry:**
  - Passively scrapes Prometheus/JSON metrics when exposed (`vLLM`, `SGLang`, `llama.cpp`, `Flare Helios`) for extra internal diagnostics, and cleanly skips when unavailable.
- **Strict Comparability Audit & Offline HTML Reports:**
  - `tokbench compare` checks model ID, workload fingerprint, `--extra-body`, prompt/output/cache-hit drift, drain cancellations, and error rate, and generates shareable single-file HTML reports with inline SVG charts (zero external CDN requests).

---

## Quick Start

### 1. Interactive Menu (Zero Flags)
```bash
python3 tokbench.py
# or with the portable single-file release:
python3 tokbench.pyz
```

### 2. Direct One-Liner Against Any Server
```bash
# Default mixed-c32 (90s steady-state + auto 1m checkpoint + live TUI + auto-saved JSON & HTML):
python3 tokbench.pyz http://127.0.0.1:8000

# Bare host:port works too:
python3 tokbench.pyz 192.168.0.213:8002 --label "vLLM TP4" -d 2m
```

### 3. Run the 6-Stage Dev-Regression Gauntlet
```bash
python3 tokbench.pyz 192.168.0.213:8002 --scenario full-diagnostic --label "main"
# Deploy candidate build / switch engine, then re-run:
python3 tokbench.pyz 192.168.0.213:8002 --scenario full-diagnostic --label "dev-pr"
```

### 4. Compare Side-by-Side + Generate Offline HTML Report
```bash
python3 tokbench.pyz compare tokbench-runs/runA.json tokbench-runs/runB.json --html diff.html

# Paste-ready GitHub / Discord Markdown table:
python3 tokbench.pyz compare tokbench-runs/runA.json tokbench-runs/runB.json --markdown
```

---

## Built-In Scenarios

| Scenario | Concurrency | Default Length | What it tests |
|---|---:|---:|---|
| `mixed-c32` *(default)* | `C=32` | `90s` | Realistic 4-class mixed serving (`Chat` + `Code` + `Docs` + `Long`) |
| `realistic-prod` | `C=32` | `2m` | Production-like C=32 mix with 2K org-wide shared prefixes, real assistant echo, log-skewed prompts & tool think times |
| `full-diagnostic` | `C=4..32` | `~4.5m` *(or `-d 20s`)* | **6-stage dev-regression gauntlet** with Engine Scorecard & stage-by-stage `compare` |
| `mixed-c4` / `mixed-c8` / `mixed-c16` / `mixed-c64` | `4 / 8 / 16 / 64` | `75s` | Full mixed-load concurrency ladder (`C=4` and `C=8` are ideal for single-GPU / Spark / dev checks) |
| `decode-saturation` | `C=32` | `60s` | Pure decode ceiling without heavy prefills (separates raw decode/speculation speed from prefill interference) |
| `prefill-storm` | `C=16` | `75s` | 12 decode lanes hammered by 4 cold 14K–28K prefills (exposes chunked-prefill decode freezes) |
| `agentic-coding` | `C=24` | `75s` | Multi-turn coding agent swarm with real assistant echo + shared 2K tool prefix |
| `kv-pressure` | `C=32` | `75s` | Long-context pressure (8K–18K prompts) testing KV saturation, eviction, and host offload |
| `mixed-open` | cap `64` | `75s` | Open-loop Poisson arrivals (`--rps 3.0`) with explicit client queue-wait tracking |
| `sweep-quick` | `1, 4, 8, 16, 32` | `22s`/stage | Staircase concurrency sweep mapping throughput scaling vs latency |

List all scenarios from CLI:
```bash
python3 tokbench.pyz scenarios
```

## Common Options

- `--menu` — open the interactive scenario/settings launcher (even when passing a URL, e.g. `tokbench.pyz 192.168.0.213:8002 --menu`)
- `-c 8` / `--concurrency 8` — override concurrency
- `-d 2m` / `--duration 3m` — human-friendly durations (`30s`, `90s`, `2m`, `1m30s`, `5m`)
- `--checkpoint 30s` / `--checkpoint 1m` / `--checkpoint 0` — rolling interval + cumulative averages (auto `1m` when duration `>= 90s`)
- `--mode open-loop --rps 2.5` — run any scenario with open-loop Poisson arrivals
- `--api-key KEY` / `--model MODEL_ID` / `--insecure` — auth, explicit model override, or self-signed HTTPS
- `--extra-body '{"chat_template_kwargs":{"enable_thinking":false}}'` — pass model/engine-specific request fields consistently across runs
- `--no-tui` / `--no-color` / `--no-save` — script-friendly plain output
- `--scenario path/to/custom.json` — run your own custom scenario JSON

## Building the Single-File `.pyz` & Running Tests

```bash
# Build portable single-file tokbench.pyz
python3 build_pyz.py

# Run the full zero-dependency test suite
python3 -m unittest discover -s tests -v
```

## License

MIT — see [LICENSE](LICENSE).
