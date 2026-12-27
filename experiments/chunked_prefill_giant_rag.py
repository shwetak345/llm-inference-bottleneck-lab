"""
Measures chunked-prefill trade-offs against vLLM using a 3-phase narrative:
  1. Baseline: N background short-prompt users streaming during warmup.
  2. Contention: Background users stay active while 1 giant-RAG prompt streams.
  3. Comparison: Re-run with vLLM chunked prefill off vs. on (via --label).

Reuses the target endpoint/model from promptfooconfig.yaml (if present and
PyYAML is installed) and records server-side /metrics histogram deltas using
the same pattern as experiments/kv_cache_exhaustion.py.

Usage (PowerShell):
  python experiments/chunked_prefill_giant_rag.py --label chunked_off --bg-users 4 --repeats 3
  python experiments/chunked_prefill_giant_rag.py --label chunked_on_8192 --bg-users 4 --repeats 3
"""

import argparse
import csv
import json
import logging
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
import httpx

try:
    import yaml  # optional; only needed to read promptfooconfig.yaml
except ImportError:
    yaml = None

logger = logging.getLogger(__name__)

SCALAR_RE = re.compile(
    r"^(vllm:(?:kv_cache_usage_perc|num_preemptions(?:_total)?|num_requests_waiting|num_requests_running))"
    r"(?:\{([^}]*)\})?\s+([0-9eE.+\-]+|NaN|Inf|-Inf)$"
)
HIST_RE = re.compile(
    r"^(vllm:[a-zA-Z0-9_:]+?)(_bucket|_sum|_count)(?:\{([^}]*)\})?\s+([0-9eE.+\-]+|NaN|Inf|-Inf)$"
)

TARGET_HISTOGRAMS = {
    "vllm:time_to_first_token_seconds",
    "vllm:request_time_per_output_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:e2e_request_latency_seconds",
    "vllm:request_prompt_tokens",
    "vllm:request_generation_tokens",
}

CSV_FIELDS = [
    "label",
    "phase",
    "run",
    "bg_users",
    "status",
    "client_tokens",
    "client_ttft_ms",
    "client_tpot_ms",
    "client_itl_p50_ms",
    "client_itl_p95_ms",
    "client_itl_max_ms",
    "client_total_ms",
    "bg_req_count",
    "bg_ttft_p95_ms",
    "bg_tpot_p95_ms",
    "bg_itl_p95_ms",
    "bg_itl_max_ms",
    "server_ttft_mean_ms",
    "server_tpot_mean_ms",
    "server_itl_mean_ms",
    "server_e2e_mean_ms",
    "server_prompt_tokens_mean",
    "server_gen_tokens_mean",
    "server_preemptions_delta",
    "server_kv_cache_pct_start",
    "server_kv_cache_pct_end",
]

_JSONL_LOCK = threading.Lock()


@dataclass
class MetricsSnapshot:
    ts: float
    scalars: dict[str, float] = field(default_factory=dict)
    hist_sums: dict[str, float] = field(default_factory=dict)
    hist_counts: dict[str, float] = field(default_factory=dict)


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil((pct / 100.0) * len(s))) - 1))
    return s[idx]


def _append_jsonl(path: Path, record: dict) -> None:
    with _JSONL_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")


def _stream_chat_completion(
    client: httpx.Client,
    *,
    chat_url: str,
    headers: dict[str, str],
    model: str,
    prompt: str,
    max_tokens: int,
) -> tuple[int, int, float | None, float | None, list[float], float, str | None]:
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "stream": True,
    }
    t0 = time.perf_counter()
    first_tok_t: float | None = None
    last_tok_t: float | None = None
    itl_ms_list: list[float] = []
    tokens = 0
    status = 0

    try:
        with client.stream("POST", chat_url, headers=headers, json=payload) as r:
            status = r.status_code
            r.raise_for_status()
            for raw_line in r.iter_lines():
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
                chunk = json.loads(data)
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                if delta.get("content"):
                    now = time.perf_counter()
                    if first_tok_t is None:
                        first_tok_t = now
                    elif last_tok_t is not None:
                        itl_ms_list.append((now - last_tok_t) * 1000.0)
                    last_tok_t = now
                    tokens += 1
    except Exception as exc:
        total_ms = (time.perf_counter() - t0) * 1000.0
        return status, tokens, None, None, itl_ms_list, total_ms, str(exc)

    total_ms = (time.perf_counter() - t0) * 1000.0
    ttft_ms = ((first_tok_t - t0) * 1000.0) if first_tok_t is not None else None
    tpot_ms = (
        ((last_tok_t - first_tok_t) * 1000.0 / (tokens - 1))
        if (first_tok_t is not None and last_tok_t is not None and tokens > 1)
        else None
    )
    return status, tokens, ttft_ms, tpot_ms, itl_ms_list, total_ms, None


class BackgroundStreamPool:
    """Runs N short-prompt streaming workers so Phase 1/2/3 capture interference."""

    def __init__(
        self,
        *,
        chat_url: str,
        api_key: str,
        model: str,
        users: int,
        max_tokens: int,
        sleep_s: float,
        jsonl_out: Path,
        label: str,
    ) -> None:
        self.chat_url = chat_url
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.model = model
        self.users = max(0, users)
        self.max_tokens = max_tokens
        self.sleep_s = sleep_s
        self.jsonl_out = jsonl_out
        self.label = label

        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._phase = "baseline"
        self._run_idx = 0
        self._records: list[dict] = []
        self._threads: list[threading.Thread] = []

    def set_context(self, phase: str, run_idx: int) -> None:
        with self._lock:
            self._phase = phase
            self._run_idx = run_idx

    def start(self) -> None:
        if self.users == 0:
            return
        for worker_id in range(self.users):
            t = threading.Thread(
                target=self._worker_loop,
                args=(worker_id,),
                name=f"bg-stream-{worker_id}",
                daemon=True,
            )
            t.start()
            self._threads.append(t)

    def stop(self) -> None:
        self._stop.set()
        for t in self._threads:
            t.join(timeout=10.0)

    def slice_records(self, start_idx: int) -> list[dict]:
        with self._lock:
            return list(self._records[start_idx:])

    def record_count(self) -> int:
        with self._lock:
            return len(self._records)

    def _worker_loop(self, worker_id: int) -> None:
        prompts = [
            "Give one short sentence on why p99 latency matters.",
            "Name two HTTP status codes for rate limiting.",
            "Explain KV cache in one brief line.",
            "What is the difference between TTFT and TPOT?",
        ]
        turn = 0
        with httpx.Client(timeout=httpx.Timeout(120.0, connect=10.0)) as client:
            while not self._stop.is_set():
                with self._lock:
                    phase = self._phase
                    run_idx = self._run_idx

                wall_ts = time.time()
                ts_utc = datetime.fromtimestamp(wall_ts, tz=timezone.utc).isoformat(
                    timespec="milliseconds"
                )
                prompt = prompts[(worker_id + turn) % len(prompts)]
                turn += 1

                status, tokens, ttft_ms, tpot_ms, itl_list, total_ms, err = _stream_chat_completion(
                    client,
                    chat_url=self.chat_url,
                    headers=self.headers,
                    model=self.model,
                    prompt=prompt,
                    max_tokens=self.max_tokens,
                )
                rec = {
                    "ts": wall_ts,
                    "ts_epoch": round(wall_ts, 3),
                    "ts_utc": ts_utc,
                    "label": self.label,
                    "phase": phase,
                    "run": run_idx,
                    "role": "bg_stream",
                    "worker_id": worker_id,
                    "status": status,
                    "tokens": tokens,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "itl_p50_ms": _percentile(itl_list, 50),
                    "itl_p95_ms": _percentile(itl_list, 95),
                    "itl_max_ms": max(itl_list) if itl_list else None,
                    "total_ms": total_ms,
                    "error": err,
                }
                with self._lock:
                    self._records.append(rec)
                _append_jsonl(self.jsonl_out, rec)

                if self._stop.wait(self.sleep_s):
                    break


def load_defaults_from_promptfoo(config_path: Path, provider_label: str) -> tuple[str, str, str]:
    """Read (base_url, model, api_key) from promptfooconfig.yaml if available."""
    default_url = "http://localhost:8000/v1/chat/completions"
    default_model = "meta-llama/Llama-3.1-8B-Instruct"
    default_key = ""

    if not config_path.exists() or yaml is None:
        return default_url, default_model, default_key

    data = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    providers = data.get("providers") or []
    chosen = None
    for p in providers:
        if isinstance(p, dict) and p.get("label") == provider_label:
            chosen = p
            break
    if chosen is None and providers and isinstance(providers[0], dict):
        chosen = providers[0]

    if not chosen:
        return default_url, default_model, default_key

    pid = str(chosen.get("id", ""))
    if pid.startswith("openai:chat:"):
        default_model = pid.split("openai:chat:", 1)[1].strip()

    cfg = chosen.get("config") or {}
    api_base = str(cfg.get("apiBaseUrl", "")).rstrip("/")
    if api_base:
        default_url = f"{api_base}/chat/completions"
    api_key = str(cfg.get("apiKey", ""))
    if api_key and api_key != "EMPTY":
        default_key = api_key

    return default_url, default_model, default_key


def _derive_metrics_url(chat_url: str) -> str:
    env_url = os.getenv("VLLM_METRICS_URL")
    if env_url:
        return env_url
    base = re.sub(r"/v1/chat/completions/?$", "", chat_url.rstrip("/"))
    return f"{base}/metrics"


def _matches_model_filter(labels: str | None, model_filter: str | None) -> bool:
    if not model_filter:
        return True
    if not labels:
        return False
    return f'model_name="{model_filter}"' in labels


def fetch_snapshot(
    client: httpx.Client,
    metrics_url: str,
    headers: dict[str, str],
    model_filter: str | None = None,
) -> MetricsSnapshot | None:
    try:
        resp = client.get(metrics_url, headers=headers, timeout=5.0)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Failed to scrape vLLM metrics from %s: %s", metrics_url, exc)
        return None

    scalars: dict[str, float] = {}
    kv_samples: list[float] = []
    hist_sums: dict[str, float] = {}
    hist_counts: dict[str, float] = {}

    for raw_line in resp.text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue

        m_scalar = SCALAR_RE.match(line)
        if m_scalar:
            name, labels, raw_val = m_scalar.group(1), m_scalar.group(2), m_scalar.group(3)
            if not _matches_model_filter(labels, model_filter):
                continue
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if name == "vllm:kv_cache_usage_perc":
                kv_samples.append(val)
            elif name.endswith("_total") or "preemptions" in name or "num_requests_" in name:
                scalars[name] = scalars.get(name, 0.0) + val
            else:
                scalars[name] = max(scalars.get(name, val), val)
            continue

        m_hist = HIST_RE.match(line)
        if m_hist:
            base, suffix, labels, raw_val = (
                m_hist.group(1),
                m_hist.group(2),
                m_hist.group(3),
                m_hist.group(4),
            )
            if base not in TARGET_HISTOGRAMS or suffix == "_bucket":
                continue
            if not _matches_model_filter(labels, model_filter):
                continue
            try:
                val = float(raw_val)
            except ValueError:
                continue
            if suffix == "_sum":
                hist_sums[base] = hist_sums.get(base, 0.0) + val
            elif suffix == "_count":
                hist_counts[base] = hist_counts.get(base, 0.0) + val

    if kv_samples:
        scalars["vllm:kv_cache_usage_perc"] = sum(kv_samples) / len(kv_samples)

    return MetricsSnapshot(time.monotonic(), scalars, hist_sums, hist_counts)


def _hist_delta_mean(
    start: MetricsSnapshot | None,
    end: MetricsSnapshot | None,
    metric: str,
    scale: float = 1.0,
) -> float | None:
    if start is None or end is None:
        return None
    d_sum = end.hist_sums.get(metric, 0.0) - start.hist_sums.get(metric, 0.0)
    d_cnt = end.hist_counts.get(metric, 0.0) - start.hist_counts.get(metric, 0.0)
    return (d_sum / d_cnt) * scale if d_cnt > 0 else None


def _preemptions_value(snap: MetricsSnapshot | None) -> float | None:
    if snap is None:
        return None
    if "vllm:num_preemptions_total" in snap.scalars:
        return snap.scalars["vllm:num_preemptions_total"]
    return snap.scalars.get("vllm:num_preemptions", 0.0)


def _kv_pct(snap: MetricsSnapshot | None) -> float | None:
    if snap is None or "vllm:kv_cache_usage_perc" not in snap.scalars:
        return None
    return snap.scalars["vllm:kv_cache_usage_perc"] * 100.0


def run_probe(
    *,
    chat_url: str,
    metrics_url: str,
    model: str,
    api_key: str,
    model_filter: str | None,
    repeats: int,
    max_tokens: int,
    repeats_rag: int,
    label: str,
    out_csv: Path,
    jsonl_out: Path,
    bg_users: int,
    bg_max_tokens: int,
    bg_sleep_s: float,
    warmup_s: float,
) -> None:
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
    huge_rag = "Runbook entry: verify RDMA link counters before scaling. " * repeats_rag
    prompt = f"{huge_rag}\nSummarize in 3 bullets."

    pool = BackgroundStreamPool(
        chat_url=chat_url,
        api_key=api_key,
        model=model,
        users=bg_users,
        max_tokens=bg_max_tokens,
        sleep_s=bg_sleep_s,
        jsonl_out=jsonl_out,
        label=label,
    )

    rows: list[dict] = []
    pool.start()
    try:
        # Phase 1: Baseline warmup with N short-prompt background users
        if warmup_s > 0 and bg_users > 0:
            pool.set_context("phase1_baseline", 0)
            logger.info(
                "[%s] Phase 1 baseline: %d bg users for %.1fs", label, bg_users, warmup_s
            )
            time.sleep(warmup_s)

        # Phase 2/3: Giant-RAG contention runs while background users keep streaming
        with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
            for run_idx in range(1, repeats + 1):
                phase_name = "phase2_giant_rag"
                pool.set_context(phase_name, run_idx)
                bg_start_idx = pool.record_count()

                start_snap = fetch_snapshot(client, metrics_url, headers, model_filter=model_filter)
                wall_ts = time.time()
                ts_utc = datetime.fromtimestamp(wall_ts, tz=timezone.utc).isoformat(
                    timespec="milliseconds"
                )

                status, tokens, ttft_ms, tpot_ms, itl_list, total_ms, err = _stream_chat_completion(
                    client,
                    chat_url=chat_url,
                    headers=headers,
                    model=model,
                    prompt=prompt,
                    max_tokens=max_tokens,
                )
                if err:
                    raise RuntimeError(f"giant_rag run={run_idx} failed (status={status}): {err}")

                end_snap = fetch_snapshot(client, metrics_url, headers, model_filter=model_filter)

                giant_rec = {
                    "ts": wall_ts,
                    "ts_epoch": round(wall_ts, 3),
                    "ts_utc": ts_utc,
                    "label": label,
                    "phase": phase_name,
                    "run": run_idx,
                    "role": "giant_rag",
                    "status": status,
                    "tokens": tokens,
                    "ttft_ms": ttft_ms,
                    "tpot_ms": tpot_ms,
                    "itl_p50_ms": _percentile(itl_list, 50),
                    "itl_p95_ms": _percentile(itl_list, 95),
                    "itl_max_ms": max(itl_list) if itl_list else None,
                    "total_ms": total_ms,
                    "error": None,
                }
                _append_jsonl(jsonl_out, giant_rec)

                bg_slice = pool.slice_records(bg_start_idx)
                bg_ttfts = [r["ttft_ms"] for r in bg_slice if r["ttft_ms"] is not None]
                bg_tpots = [r["tpot_ms"] for r in bg_slice if r["tpot_ms"] is not None]
                bg_itls_p95 = [r["itl_p95_ms"] for r in bg_slice if r["itl_p95_ms"] is not None]
                bg_itls_max = [r["itl_max_ms"] for r in bg_slice if r["itl_max_ms"] is not None]

                s_ttft = _hist_delta_mean(start_snap, end_snap, "vllm:time_to_first_token_seconds", 1000.0)
                s_tpot = _hist_delta_mean(start_snap, end_snap, "vllm:request_time_per_output_token_seconds", 1000.0)
                s_itl = _hist_delta_mean(start_snap, end_snap, "vllm:inter_token_latency_seconds", 1000.0)
                s_e2e = _hist_delta_mean(start_snap, end_snap, "vllm:e2e_request_latency_seconds", 1000.0)
                s_ptok = _hist_delta_mean(start_snap, end_snap, "vllm:request_prompt_tokens", 1.0)
                s_gtok = _hist_delta_mean(start_snap, end_snap, "vllm:request_generation_tokens", 1.0)

                p_start = _preemptions_value(start_snap)
                p_end = _preemptions_value(end_snap)
                p_delta = (p_end - p_start) if (p_start is not None and p_end is not None) else None
                kv_start = _kv_pct(start_snap)
                kv_end = _kv_pct(end_snap)

                def _fmt(val: float | None, suffix: str = "ms") -> str:
                    return f"{val:.1f}{suffix}" if val is not None else "n/a"

                print(
                    f"[{label}] run={run_idx} bg_n={len(bg_slice)} "
                    f"giant(ttft={_fmt(ttft_ms)}, tpot={_fmt(tpot_ms)}, itl_p95={_fmt(_percentile(itl_list, 95))}) | "
                    f"bg(ttft_p95={_fmt(_percentile(bg_ttfts, 95))}, itl_p95={_fmt(_percentile(bg_itls_p95, 95))}, itl_max={_fmt(max(bg_itls_max) if bg_itls_max else None)}) | "
                    f"kv={_fmt(kv_start, '%')}->{_fmt(kv_end, '%')} preempt={p_delta}"
                )

                rows.append({
                    "label": label,
                    "phase": phase_name,
                    "run": run_idx,
                    "bg_users": bg_users,
                    "status": status,
                    "client_tokens": tokens,
                    "client_ttft_ms": ttft_ms,
                    "client_tpot_ms": tpot_ms,
                    "client_itl_p50_ms": _percentile(itl_list, 50),
                    "client_itl_p95_ms": _percentile(itl_list, 95),
                    "client_itl_max_ms": max(itl_list) if itl_list else None,
                    "client_total_ms": total_ms,
                    "bg_req_count": len(bg_slice),
                    "bg_ttft_p95_ms": _percentile(bg_ttfts, 95),
                    "bg_tpot_p95_ms": _percentile(bg_tpots, 95),
                    "bg_itl_p95_ms": _percentile(bg_itls_p95, 95),
                    "bg_itl_max_ms": max(bg_itls_max) if bg_itls_max else None,
                    "server_ttft_mean_ms": s_ttft,
                    "server_tpot_mean_ms": s_tpot,
                    "server_itl_mean_ms": s_itl,
                    "server_e2e_mean_ms": s_e2e,
                    "server_prompt_tokens_mean": s_ptok,
                    "server_gen_tokens_mean": s_gtok,
                    "server_preemptions_delta": p_delta,
                    "server_kv_cache_pct_start": kv_start,
                    "server_kv_cache_pct_end": kv_end,
                })
    finally:
        pool.stop()

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Appended results to {out_csv} and stream log to {jsonl_out}")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--promptfoo-config", type=Path, default=Path("promptfooconfig.yaml"))
    parser.add_argument("--provider-label", default="bf16-baseline")
    parser.add_argument("--model-label", default=None, help="Optional model_name label filter for /metrics")
    parser.add_argument("--label", default="default", help="e.g. chunked_off or chunked_on_8192")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rag-repeats", type=int, default=1800)
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--bg-users", type=int, default=4, help="Concurrent short-prompt background users")
    parser.add_argument("--bg-max-tokens", type=int, default=48)
    parser.add_argument("--bg-sleep-s", type=float, default=0.5)
    parser.add_argument("--warmup-s", type=float, default=15.0, help="Phase 1 baseline duration in seconds")
    parser.add_argument("--out", type=Path, default=Path("results/chunked_prefill.csv"))
    parser.add_argument("--jsonl-out", type=Path, default=Path("results/chunked_prefill_events.jsonl"))
    args = parser.parse_args()

    pf_url, pf_model, pf_key = load_defaults_from_promptfoo(
        args.promptfoo_config, args.provider_label
    )
    chat_url = os.getenv("VLLM_URL", pf_url)
    model = os.getenv("MODEL_NAME", pf_model)
    api_key = os.getenv("VLLM_API_KEY", pf_key)
    metrics_url = _derive_metrics_url(chat_url)

    run_probe(
        chat_url=chat_url,
        metrics_url=metrics_url,
        model=model,
        api_key=api_key,
        model_filter=args.model_label,
        repeats=args.repeats,
        max_tokens=args.max_tokens,
        repeats_rag=args.rag_repeats,
        label=args.label,
        out_csv=args.out,
        jsonl_out=args.jsonl_out,
        bg_users=args.bg_users,
        bg_max_tokens=args.bg_max_tokens,
        bg_sleep_s=args.bg_sleep_s,
        warmup_s=args.warmup_s,
    )


if __name__ == "__main__":
    main()
