"""
Locust stateful multi-turn KV-cache exhaustion workload for vLLM.

Simulates growing per-user conversation histories (seeded with a light RAG
policy note) plus periodic no-RAG probes, and appends JSONL records to
`results/locust_requests.jsonl` for `experiments/kv_cache_exhaustion.py`.

Environment variables:
  MODEL_NAME           Target model ID (default: meta-llama/Llama-3.1-8B-Instruct)
  VLLM_API_KEY         Optional Bearer token
  REQUEST_TIMEOUT      Read timeout in seconds (default: 180)
  MAX_TURNS_PER_USER   Reset history after N turns to avoid 400 context errors (default: 12)
  RAG_SEED_REPEATS     Repeats of the seed policy line (default: 120)
  REQUESTS_JSONL       Output JSONL path (default: results/locust_requests.jsonl)
  INCLUDE_USAGE        Set to "0" to omit stream_options.include_usage (default: "1")

Example run:
  locust -f loadtest/kv_exhaustion_locustfile.py --host http://localhost:8000 --headless -u 6 -r 2 -t 3m

"""

import json
import os
import threading
import time
from datetime import datetime, timezone
from collections import defaultdict
from pathlib import Path
from locust import HttpUser, between, events, task

MODEL = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
API_KEY = os.getenv("VLLM_API_KEY", "")
REQUEST_TIMEOUT = float(os.getenv("REQUEST_TIMEOUT", "180.0"))
MAX_TURNS_PER_USER = int(os.getenv("MAX_TURNS_PER_USER", "12"))
RAG_SEED_REPEATS = int(os.getenv("RAG_SEED_REPEATS", "120"))
REQUESTS_JSONL = Path(os.getenv("REQUESTS_JSONL", "results/locust_requests.jsonl"))
INCLUDE_USAGE = os.getenv("INCLUDE_USAGE", "1") != "0"

RAG_SEED = "Policy note: rotate API keys every 90 days. " * max(1, RAG_SEED_REPEATS)

_FILE_LOCK = threading.Lock()
_USER_SEQ_LOCK = threading.Lock()
_USER_SEQ = 0
_METRIC_SAMPLES: dict[str, list[float]] = defaultdict(list)


def _next_session_id() -> int:
    global _USER_SEQ
    with _USER_SEQ_LOCK:
        _USER_SEQ += 1
        return _USER_SEQ


def _append_jsonl(record: dict) -> None:
    with _FILE_LOCK:
        REQUESTS_JSONL.parent.mkdir(parents=True, exist_ok=True)
        with REQUESTS_JSONL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def _record_custom_metric(name: str, value_ms: float, length: int = 1) -> None:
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
    print("\n=== KV Exhaustion Custom Latency Summary (ms) ===")
    for name in sorted(_METRIC_SAMPLES):
        vals = sorted(_METRIC_SAMPLES[name])
        n = len(vals)
        p50 = vals[int(0.50 * (n - 1))]
        p95 = vals[int(0.95 * (n - 1))]
        p99 = vals[int(0.99 * (n - 1))]
        print(f"  {name:24s} n={n:4d}  p50={p50:7.1f}  p95={p95:7.1f}  p99={p99:7.1f}")


class KVExhaustionUser(HttpUser):
    wait_time = between(0.5, 2.0)

    def on_start(self) -> None:
        self.headers = {"Content-Type": "application/json"}
        if API_KEY:
            self.headers["Authorization"] = f"Bearer {API_KEY}"
        self.session_id = _next_session_id()
        self.turn = 0
        self._reset_history()

    def _reset_history(self) -> None:
        self.turn = 0
        self.history: list[dict] = [
            {"role": "user", "content": f"Context:\n{RAG_SEED}\nStart session {self.session_id}."}
        ]

    def _write_record(
        self,
        *,
        wall_ts: float,
        ts_epoch: float,
        ts_utc: str,
        tag: str,
        metric_group: str,
        status: int,
        prompt_tokens: int | None,
        approx_prompt_tokens: int,
        completion_tokens: int | None,
        tokens: int,
        ttft_ms: float | None,
        tpot_ms: float | None,
        total_ms: float,
        error: str | None = None,
    ) -> None:
        _append_jsonl({
            "ts": wall_ts,
            "ts_epoch": round(wall_ts, 3),
            "ts_utc":ts_utc,
            "session_id": self.session_id,
            "turn": self.turn,
            "tag": tag,
            "metric_group": metric_group,
            "status": status,
            "prompt_tokens": prompt_tokens,
            "approx_prompt_tokens": approx_prompt_tokens,
            "completion_tokens": completion_tokens,
            "tokens": tokens,
            "ttft_ms": ttft_ms,
            "tpot_ms": tpot_ms,
            "total_ms": total_ms,
            "error": error,
        })

    def _stream_chat(
        self,
        tag: str,
        metric_group: str,
        messages: list[dict],
        max_tokens: int,
    ) -> tuple[bool, str | None]:
        payload: dict = {
            "model": MODEL,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": True,
        }
        if INCLUDE_USAGE:
            payload["stream_options"] = {"include_usage": True}

        approx_prompt_tokens = sum(len(str(m.get("content", ""))) for m in messages) // 4
        prompt_tokens = None
        completion_tokens = None

        t0 = time.perf_counter()
        wall_ts = time.time()
        ts_utc = datetime.fromtimestamp(wall_ts, tz=timezone.utc).isoformat(timespec="milliseconds")
        first_tok_t = None
        last_tok_t = None
        tokens = 0
        status = 0
        collected_text: list[str] = []

        try:
            with self.client.post(
                "/v1/chat/completions",
                headers=self.headers,
                json=payload,
                stream=True,
                timeout=REQUEST_TIMEOUT,
                catch_response=True,
                name=f"{metric_group}_e2e",
            ) as resp:
                status = resp.status_code
                if status != 200:
                    err_msg = f"HTTP {status}"
                    resp.failure(err_msg)
                    self._write_record(
                        wall_ts=wall_ts,
                        ts_epoch=round(wall_ts, 3),
                        ts_utc=ts_utc,
                        tag=tag,
                        metric_group=metric_group,
                        status=status,
                        prompt_tokens=None,
                        approx_prompt_tokens=approx_prompt_tokens,
                        completion_tokens=None,
                        tokens=0,
                        ttft_ms=None,
                        tpot_ms=None,
                        total_ms=(time.perf_counter() - t0) * 1000.0,
                        error=err_msg,
                    )
                    return False, None

                for raw_line in resp.iter_lines(decode_unicode=True):
                    if not raw_line:
                        continue
                    line = (
                        raw_line.decode("utf-8", errors="replace")
                        if isinstance(raw_line, bytes)
                        else raw_line
                    ).strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        break

                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError as exc:
                        err_msg = f"Invalid SSE JSON: {exc}"
                        resp.failure(err_msg)
                        self._write_record(
                            wall_ts=wall_ts,
                            ts_epoch=round(wall_ts, 3),
                            ts_utc=ts_utc,
                            tag=tag,
                            metric_group=metric_group,
                            status=status,
                            prompt_tokens=prompt_tokens,
                            approx_prompt_tokens=approx_prompt_tokens,
                            completion_tokens=completion_tokens,
                            tokens=tokens,
                            ttft_ms=None,
                            tpot_ms=None,
                            total_ms=(time.perf_counter() - t0) * 1000.0,
                            error=err_msg,
                        )
                        return False, None

                    usage = chunk.get("usage")
                    if isinstance(usage, dict):
                        if usage.get("prompt_tokens") is not None:
                            prompt_tokens = usage["prompt_tokens"]
                        if usage.get("completion_tokens") is not None:
                            completion_tokens = usage["completion_tokens"]

                    choices = chunk.get("choices") or []
                    if not choices:
                        continue
                    delta = choices[0].get("delta") or {}
                    content = delta.get("content")
                    if content:
                        now = time.perf_counter()
                        if first_tok_t is None:
                            first_tok_t = now
                        last_tok_t = now
                        tokens += 1
                        collected_text.append(content)

                if tokens == 0:
                    err_msg = "Stream completed with 0 content tokens"
                    resp.failure(err_msg)
                    self._write_record(
                        wall_ts=wall_ts,
                        ts_epoch=round(wall_ts, 3),
                        ts_utc=ts_utc,
                        tag=tag,
                        metric_group=metric_group,
                        status=status,
                        prompt_tokens=prompt_tokens,
                        approx_prompt_tokens=approx_prompt_tokens,
                        completion_tokens=completion_tokens,
                        tokens=0,
                        ttft_ms=None,
                        tpot_ms=None,
                        total_ms=(time.perf_counter() - t0) * 1000.0,
                        error=err_msg,
                    )
                    return False, None
                resp.success()
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            events.request.fire(
                request_type="LLM",
                name=f"{metric_group}_stream_err",
                response_time=elapsed_ms,
                response_length=0,
                exception=exc,
            )
            self._write_record(
                wall_ts=wall_ts,
                ts_epoch=round(wall_ts, 3),
                ts_utc=ts_utc,
                tag=tag,
                metric_group=metric_group,
                status=status,
                prompt_tokens=prompt_tokens,
                approx_prompt_tokens=approx_prompt_tokens,
                completion_tokens=completion_tokens,
                tokens=tokens,
                ttft_ms=None,
                tpot_ms=None,
                total_ms=elapsed_ms,
                error=str(exc),
            )
            return False, None

        total_ms = (time.perf_counter() - t0) * 1000.0
        ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else None
        tpot_ms = (
            ((last_tok_t - first_tok_t) * 1000.0 / (tokens - 1))
            if (first_tok_t is not None and last_tok_t is not None and tokens > 1)
            else None
        )

        if ttft_ms is not None:
            _record_custom_metric(f"{metric_group}_ttft", ttft_ms, length=tokens)
        if tpot_ms is not None:
            _record_custom_metric(f"{metric_group}_tpot", tpot_ms, length=tokens)

        self._write_record(
            wall_ts=wall_ts,
            ts_epoch=round(wall_ts, 3),
            ts_utc=ts_utc,
            tag=tag,
            metric_group=metric_group,
            status=status,
            prompt_tokens=prompt_tokens,
            approx_prompt_tokens=approx_prompt_tokens,
            completion_tokens=completion_tokens,
            tokens=tokens,
            ttft_ms=ttft_ms,
            tpot_ms=tpot_ms,
            total_ms=total_ms,
            error=None,
        )
        return True, "".join(collected_text)

    @task(8)
    def multi_turn_session(self) -> None:
        if self.turn >= MAX_TURNS_PER_USER:
            self._reset_history()

        self.turn += 1
        ok, reply = self._stream_chat(
            f"sess_t{self.turn}",
            "multi_turn",
            self.history,
            max_tokens=160,
        )
        if ok and reply:
            self.history.append({"role": "assistant", "content": reply[:800]})
            self.history.append({
                "role": "user",
                "content": f"Follow-up {self.turn}: summarize key rules briefly.",
            })

    @task(2)
    def no_rag_probe(self) -> None:
        probe_msgs = [{"role": "user", "content": "What is 2+2?"}]
        self._stream_chat("probe_no_rag", "probe_no_rag", probe_msgs, max_tokens=32)