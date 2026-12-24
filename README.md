# LLM Inference Bottleneck Lab

Hands-on benchmarking and telemetry lab to reproduce and diagnose LLM inference bottlenecks—KV-cache exhaustion/preemptions, chunked-prefill trade-offs, concurrency tail-latency cliffs, and quantization/optimization quality regressions—using `meta-llama/Llama-3.1-8B-Instruct`, `vLLM`, Locust, and Promptfoo.

## Architecture Overview

- **Client / Orchestration (Windows laptop + VS Code):** Runs Locust load tests, experiment scripts, metrics scrapers, and Promptfoo evaluations against `http://localhost:8000` (forwarded via SSH tunnel).
- **Inference Runtime (Headless NVIDIA DGX Spark):** Runs `vLLM` serving `meta-llama/Llama-3.1-8B-Instruct` with an OpenAI-compatible `/v1` API and Prometheus `/metrics` endpoint. Note: DGX Spark uses unified memory (128 GB shared pool), so leave headroom for the OS and containers, and verify whether `DCGM` metrics are available in your environment before relying on them.

## Repository Layout

```text
llm-inference-bottleneck-lab/
├── README.md
├── .gitignore
├── requirements.txt
├── loadtest/
│   └── locustfile.py
├── experiments/
│   ├── 01_kv_cache_exhaustion.py
│   ├── 02_chunked_prefill_giant_rag.py
│   └── scrape_vllm_metrics.py
├── evals/
│   └── promptfooconfig.yaml
└── results/

```

## Key Dependencies

- **`locust`:** Load-testing tool used to simulate concurrent user traffic and record custom streaming TTFT, TPOT, and end-to-end latency metrics.
- **`httpx`:** Async/sync HTTP client used to stream Server-Sent Events (SSE) responses from `vLLM` and scrape its Prometheus `/metrics` endpoint.
- **`pandas`:** Data-analysis library used to parse, aggregate, and compute percentiles (`p50`/`p95`/`p99`) on Locust CSVs and metrics snapshots.
- **`matplotlib`:** Plotting library used to generate charts comparing latency curves, KV-cache occupancy, and tail-latency cliffs.
- **`prometheus-client`:** Prometheus client library for working with metric types and exposition formats alongside `vLLM` telemetry.

## Local Setup (Windows + `uv` + `.venv`)

Follow these steps to recreate the Windows client environment from scratch (e.g., on a new machine or after deleting `.venv`).

### Prerequisites

* **Python 3.13** (managed or downloaded automatically by `uv`)

* [**`uv`**](https://docs.astral.sh/uv/) installed (`winget install --id=astral-sh.uv -e` or via PowerShell installer)

* **VS Code** (with the Python extension)

* **Node.js / `npx`** *(optional, required only for running Promptfoo evals in Scenario 4)*

### Step-by-Step Setup

1. **Navigate to the project root:**

   ```
   cd C:\Users\shwet\projects\llm-inference-bottleneck-lab
   
   ```

2. **Create the virtual environment with `uv`:**

   ```
   uv venv .venv --python 3.13
   
   ```

3. **Allow local PowerShell scripts (one-time per Windows user profile):**
   If you see an `UnauthorizedAccess` / execution policy error when activating `.venv`, run this once:

   ```
   Set-ExecutionPolicy -Scope CurrentUser -ExecutionPolicy RemoteSigned -Force
   
   ```

4. **Activate the virtual environment:**

   ```
   .\.venv\Scripts\Activate.ps1
   
   ```

   You should see `(.venv)` at the start of your PowerShell prompt.
   *(Alternative without changing execution policy: run commands via `uv run --python .venv\Scripts\python.exe <command>`.)*

5. **Install project dependencies:**

   ```
   uv pip install -r requirements.txt
   
   ```

   *(If setting up without `requirements.txt`: `uv pip install locust httpx pandas matplotlib prometheus-client`, then save the lockfile with `uv pip freeze > requirements.txt`.)*

6. **Verify the environment:**

   ```
   python --version
   
   ```

   Confirm it prints `Python 3.13.x`.

7. **Select the interpreter in VS Code:**
   Press `Ctrl+Shift+P` → **Python: Select Interpreter** → choose `.\.venv\Scripts\python.exe`.

8. **Verify optional Promptfoo CLI (for Scenario 4 evals):**

   ```
   npx promptfoo@latest --version
   
   ```

### Quick Reminder When Returning Later

1. Open the repo in VS Code and activate the environment: `.\.venv\Scripts\Activate.ps1`
2. Open an SSH tunnel to the DGX Spark host: `ssh -L 8000:localhost:8000 <user>@<dgx-spark-ip>`
3. Run your experiment scripts or Locust load tests against `http://localhost:8000`.