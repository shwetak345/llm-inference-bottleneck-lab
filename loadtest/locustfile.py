"""
Locust streaming workload for vLLM bottleneck benchmarking.

Traffic mix in every load band (Case 1 low, Case 2 medium, Case 3 saturation):
  - 50% small_no_rag  (decode / queue-wait sensitivity)
  - 30% small_rag     (moderate KV-cache footprint)
  - 20% large_rag     (prefill burst & chunked-prefill interference)

Environment variables:
  MODEL_NAME       Target model ID (default: meta-llama/Llama-3.1-8B-Instruct)
  VLLM_API_KEY     Optional Bearer token
  REQUEST_TIMEOUT  Read timeout in seconds (default: 180)

Example runs:
  locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 4  -r 1 -t 2m --csv results/case1_low
  locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 16 -r 2 -t 3m --csv results/case2_medium
  locust -f loadtest/locustfile.py --host http://localhost:8000 --headless -u 48 -r 6 -t 3m --csv results/case3_high
"""

import json
import os
import time
from collections import defaultdict
from locust import HttpUser, between, events, task

MODEL = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
API_KEY = os.getenv("VLLM_API_KEY", "")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "180.0"))

SMALL_PROMPT = "Explain what KV cache does in two sentences."
SMALL_RAG_CTX = "Kubernetes schedules Pods onto Nodes using kube-scheduler. " * 25
LARGE_RAG_CTX = (
    "InfiniBand and GPUDirect RDMA allow direct GPU-to-GPU memory transfers "
    "across racks while DPUs offload network and storage tasks. " * 280
)

_METRIC_SAMPLES: dict[str, list[float]] = defaultdict(list)


def record_custom_metric(name: str, value_ms: float, length: int = 1) -> None:
    _METRIC_SAMPLES[name].append(value_ms)
    events.request.fire(
        request_type="LLM",
        name=name,
        response_time=value_ms,
        response_length=max(1, length),
        exception=None,
    )


@events.quitting.add_listener
def _print_custom_summary(environment, **kwargs) -> None:
    if not _METRIC_SAMPLES:
        return
    print("\n=== Custom Streaming Latency Summary (ms) ===")
    for name in sorted(_METRIC_SAMPLES):
        vals = sorted(_METRIC_SAMPLES[name])
        n = len(vals)
        p50 = vals[int(0.50 * (n - 1))]
        p95 = vals[int(0.95 * (n - 1))]
        p99 = vals[int(0.99 * (n - 1))]
        print(f"  {name:22s} n={n:4d}  p50={p50:7.1f}  p95={p95:7.1f}  p99={p99:7.1f}")


class LLMWorkloadUser(HttpUser):
    wait_time = between(0.2, 1.0)

    def on_start(self) -> None:
        self.headers = {"Content-Type": "application/json"}
        if API_KEY:
            self.headers["Authorization"] = f"Bearer {API_KEY}"

    def _run_stream_request(self, label: str, prompt: str, max_tokens: int = 128) -> None:
        payload = {
            "model": MODEL,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
        start = time.perf_counter()
        first_token_time = None
        last_token_time = None
        token_count = 0

        try:
            with self.client.post(
                "/v1/chat/completions",
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=REQUEST_TIMEOUT,
                catch_response=True,
                name=f"{label}_e2e",
            ) as resp:
                if resp.status_code != 200:
                    resp.failure(f"HTTP {resp.status_code}")
                    return

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = raw_line.decode("utf-8", errors="replace") if isinstance(raw_line, bytes) else raw_line
                    line = line.strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        resp.failure(f"Invalid SSE JSON: {exc}")
                        return

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        now = time.perf_counter()
                        if first_token_time is None:
                            first_token_time = now
                        last_token_time = now
                        token_count += 1

                if token_count == 0:
                    resp.failure("Stream completed with 0 content tokens")
                    return
                resp.success()
        except Exception as exc:
            events.request.fire(
                request_type="LLM",
                name=f"{label}_stream_err",
                response_time=(time.perf_counter() - start) * 1000.0,
                response_length=0,
                exception=exc,
            )
            return

        if first_token_time is not None:
            ttft_ms = (first_token_time - start) * 1000.0
            record_custom_metric(f"{label}_ttft", ttft_ms, length=token_count)
            if token_count > 1 and last_token_time is not None:
                tpot_ms = ((last_token_time - first_token_time) / (token_count - 1)) * 1000.0
                record_custom_metric(f"{label}_tpot", tpot_ms, length=token_count)

    @task(5)
    def small_no_rag(self) -> None:
        self._run_stream_request("small_no_rag", SMALL_PROMPT, max_tokens=96)

    @task(3)
    def small_with_rag(self) -> None:
        prompt = f"Context:\n{SMALL_RAG_CTX}\n\nQuestion: What schedules Pods onto Nodes?"
        self._run_stream_request("small_rag", prompt, max_tokens=128)

    @task(2)
    def large_with_rag(self) -> None:
        prompt = f"Context:\n{LARGE_RAG_CTX}\n\nQuestion: Summarize the role of DPUs and RDMA."
        self._run_stream_request("large_rag", prompt, max_tokens=160)