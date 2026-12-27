# KV Cache Exhaustion & Preemptions — Experiment Notes

This guide outlines how `scrape_vllm_metrics.py`, `loadtest/kv_exhaustion_locustfile.py`, and `experiments/kv_cache_exhaustion.py` work together to reproduce, measure, and plot KV cache exhaustion and request preemptions against vLLM.

## 1. End-to-End Flow for KV Cache Exhaustion & Preemptions

1. **Start the `/metrics` scraper (Terminal 1):**
   Polls vLLM's `/metrics` endpoint every `interval` seconds (default `2.0s`), flushes each row immediately, and writes `timestamp`, `vllm:kv_cache_usage_perc`, `vllm:num_preemptions`, `vllm:num_preemptions_total`, `vllm:num_requests_waiting`, and `vllm:num_requests_running` to `results/vllm_metrics.csv`.

2. **Drive stateful KV growth (Terminal 2):**
   Run Locust against vLLM using `loadtest/kv_exhaustion_locustfile.py` so multi-turn conversations accumulate context and no-RAG probes hit the engine, appending per-request records to `results/locust_requests.jsonl`.

3. **Stop & analyze (after the ramp/saturation window):**
   Stop Locust, then stop `scrape_vllm_metrics.py` with `Ctrl+C` so the CSV closes cleanly.

4. **Compute deltas & render plots (Terminal 2):**
   Run `experiments/kv_cache_exhaustion.py` pointing at `results/vllm_metrics.csv`, `results/locust_requests.jsonl`, `--watch-seconds` (if you want a fresh start/end histogram delta window), `--summary-out`, and `--plot`.

The 3-file mental model for Scenario #1:
- `loadtest/kv_exhaustion_locustfile.py` = the traffic maker (80% growing multi-turn chats to fill KV cache, 20% tiny no-RAG probes to check latency).
- `scrape_vllm_metrics.py` = the movie camera (polls `/metrics` every ~2s to write the curve to `results/vllm_metrics.csv`).
- `experiments/kv_cache_exhaustion.py` = the receipt + chart maker (reads the CSV/JSONL to draw the 2x2 PNG, and uses `watch_window()` to take two snapshots—start and end—for window averages and deltas).


## 2. PowerShell Execution Sequence

```powershell
.venv\Scripts\Activate.ps1

# Terminal 1: start sidecar scraper (leave running during the load test)
python scrape_vllm_metrics.py --url http://localhost:8000/metrics --out results\vllm_metrics.csv --interval 1.0

# Terminal 2: run Locust load generator (adjust host/users/duration to your target)
locust -f loadtest\kv_exhaustion_locustfile.py --headless -u 16 -r 2 -t 3m --host http://localhost:8000

# Stop Terminal 1 with Ctrl+C, then generate summary + 2x2 PNG
python experiments\kv_cache_exhaustion.py `
  --metrics-csv results\vllm_metrics.csv `
  --requests-jsonl results\locust_requests.jsonl `
  --summary-out results\kv_window_summary.json `
  --plot results\kv_cache_exhaustion.png
```

## 3. What Metrics to Record & How to Read Them

* **KV Cache Usage (`vllm:kv_cache_usage_perc`):** Watch for the climb past your ~90% threshold. Note that `scrape_vllm_metrics.py` takes `max` across series while `kv_cache_exhaustion.py` averages `kv_samples` in `fetch_snapshot()`, so keep a single model/replica target when comparing runs.
* **Preemptions (`vllm:num_preemptions_total` / `vllm:num_preemptions`):** Look for the step-up *after* KV cache hits ceiling—that confirms eviction/recompute pressure rather than just slow compute.
* **Scheduler Queue Depth (`num_requests_running` vs. `num_requests_waiting`):** `running` flatlining while `waiting` climbs shows admission backpressure.
* **Request-Size & Histogram Deltas:** Pair the Locust token histogram in panel `(1, 1)` with `kv_window_summary.json` (`preemptions_delta`, `ttft_mean_ms`, `tpot_mean_ms`, `itl_mean_ms`, `e2e_mean_ms`) to separate queue wait (TTFT) from decode stalls (TPOT/ITL).

## 4. Two Gotchas to Watch in `scrape_vllm_metrics.py`

* **Overwrite on start:** `out_csv.open("w", ...)` truncates `results/vllm_metrics.csv` on every launch—copy or label the file between runs (e.g., `results\vllm_metrics_run1.csv`) before starting the next test.
* **No `--model-label` filter yet:** Unlike `kv_cache_exhaustion.py`, `scrape_vllm_metrics.py` aggregates across every matching series in `/metrics`, which is fine for one vLLM instance and noisy if a proxy/exporter exposes multiple models.

# Prefill–Decode Interference ("Chunked Prefill" Trade-Offs) — Experiment Notes

This section covers **Scenario #2** using `experiments/chunked_prefill_giant_rag.py` alongside `scrape_vllm_metrics.py` as a 2-second sidecar poller.

## 1. End-to-End Flow for Prefill–Decode Interference

1. **Start the sidecar `/metrics` scraper (Terminal 1):**
   Poll vLLM's `/metrics` endpoint every `2.0s` into a **separate** CSV (e.g., `results\vllm_metrics_giant_rag.csv`) so it does not overwrite Scenario #1's `results\vllm_metrics.csv`[cite: 3, 8].

2. **Run the 2-phase interference probe (Terminal 2):**
   `experiments/chunked_prefill_giant_rag.py` starts `BackgroundStreamPool` with `--bg-users` short-prompt workers (`phase1_baseline` during `--warmup-s`), then keeps them streaming while injecting `--repeats` giant-RAG prompts (`phase2_giant_rag`). It appends per-request events to `results\chunked_prefill_events.jsonl` and summary rows to `results\chunked_prefill.csv`.

3. **Stop & correlate (after the probe finishes):**
   Stop `scrape_vllm_metrics.py` with `Ctrl+C`, then align `ts_epoch` / `ts_utc` in the CSV and JSONL to locate the giant-RAG contention windows.

The 2-part mental model for Scenario #2:
- `experiments/chunked_prefill_giant_rag.py` = **the contention runner + boundary receipt** (streams background users + giant-RAG prompts, captures per-chunk ITL in JSONL, takes start/end `/metrics` deltas around each run, and appends CSV rows).
- `scrape_vllm_metrics.py` = **the 2-second movie camera** (captures the mid-prefill KV-cache jump, running/waiting counts, and preemption steps that start/end snapshots can miss).

## 2. PowerShell Execution Sequence (Baseline / Single-Config Run)

```powershell
.venv\Scripts\Activate.ps1

# Terminal 1: 2-second sidecar scraper for Scenario #2
python scrape_vllm_metrics.py --url http://localhost:8000/metrics --out results\vllm_metrics_giant_rag.csv --interval 2.0

# Terminal 2: Phase 1 baseline warmup + Phase 2 giant-RAG contention (no Phase 3 restart needed)
python experiments\chunked_prefill_giant_rag.py `
  --label chunked_off `
  --bg-users 4 `
  --warmup-s 15 `
  --repeats 3 `
  --rag-repeats 1800 `
  --out results\chunked_prefill.csv `
  --jsonl-out results\chunked_prefill_events.jsonl

```

## 3. Optimization Regressions (Promptfoo) — Evaluation Notes
Run your eval from the repo root:

```powershell
cd C:\Users\shwet\projects\llm-inference-bottleneck-lab
promptfoo eval --no-cache

```