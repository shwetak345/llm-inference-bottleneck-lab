# LLM Inference Bottleneck Lab

Hands-on benchmarking and telemetry lab to reproduce and diagnose LLM inference bottlenecks—KV-cache exhaustion/preemptions, chunked-prefill trade-offs, concurrency tail-latency cliffs, and quantization/optimization quality regressions—using `meta-llama/Llama-3.1-8B-Instruct`, `vLLM`, Locust, and Promptfoo.

## Architecture Overview

- **Client / Orchestration (Windows laptop + VS Code):** Runs Locust load tests, experiment scripts, metrics scrapers, and Promptfoo evaluations against `http://localhost:8000` (forwarded via SSH tunnel).
- **Inference Runtime (Headless NVIDIA DGX Spark):** Runs `vLLM` serving `meta-llama/Llama-3.1-8B-Instruct` with an OpenAI-compatible `/v1` API and Prometheus `/metrics` endpoint. Note: DGX Spark uses unified memory (128 GB shared pool), so leave headroom for the OS and containers, and verify whether `DCGM` metrics are available in your environment before relying on them.

## Repository Layout

```text

llm-inference-bottleneck-lab/
├── .gitignore
├── LICENSE
├── README.md
├── promptfooconfig.yaml
├── requirements.txt
├── evals/
│   └── promptfooconfig.yaml
├── experiments/
│   ├── chunked_prefill_giant_rag.py
│   ├── kv_cache_exhaustion.py
│   └── scrape_vllm_metrics.py
└── loadtest/
    ├── kv_exhaustion_locustfile.py
    └── locustfile.py

```

## Key Dependencies

- **`locust`:** Load-testing tool used to simulate concurrent user traffic and record custom streaming TTFT, TPOT, and end-to-end latency metrics.
- **`httpx`:** Async/sync HTTP client used to stream Server-Sent Events (SSE) responses from `vLLM` and scrape its Prometheus `/metrics` endpoint.
- **`pandas`:** Data-analysis library used to parse, aggregate, and compute percentiles (`p50`/`p95`/`p99`) on Locust CSVs and metrics snapshots.
- **`matplotlib`:** Plotting library used to generate charts comparing latency curves, KV-cache occupancy, and tail-latency cliffs.
- **`prometheus-client`:** Prometheus client library for working with metric types and exposition formats alongside `vLLM` telemetry.
