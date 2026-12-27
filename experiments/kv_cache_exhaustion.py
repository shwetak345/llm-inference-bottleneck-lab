# Post-run / window analyzer for KV Cache Exhaustion & Request Preemptions.
# Consumes vLLM /metrics snapshots (or a saved metrics CSV) and optional
# Locust per-request logs to compute deltas and render plots.

import argparse
import asyncio
import csv
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from pathlib import Path
import httpx

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

METRICS_URL = os.getenv("VLLM_METRICS_URL", "http://localhost:8000/metrics")
API_KEY = os.getenv("VLLM_API_KEY", "")

SCALAR_RE = re.compile(
    r"^(vllm:(?:kv_cache_usage_perc|num_preemptions(?:_total)?|num_requests_waiting|num_requests_running))(?:\{([^}]*)\})?\s+([0-9eE.+\-]+|NaN|Inf|-Inf)$"
)
HIST_RE = re.compile(
    r"^(vllm:[a-zA-Z0-9_:]+?)(_bucket|_sum|_count)(?:\{([^}]*)\})?\s+([0-9eE.+\-]+|NaN|Inf|-Inf)$"
)

# request_time_per_output_token_seconds: Per-request average decode time:
#                                        (request_end_time - first_token_time) / output_tokens

# inter_token_latency_seconds: Step-to-step gap between consecutive output tokens
#                              (time elapsed between token $t_{i-1}$ and token $t_i$).

# request_prompt_tokens: Input tokens processed for each request (prompt + any retained/recomputed context).

# request_generation_tokens: Output tokens generated during decoding for each request
TARGET_HISTOGRAMS = {
    "vllm:time_to_first_token_seconds",
    "vllm:request_time_per_output_token_seconds",
    "vllm:inter_token_latency_seconds",
    "vllm:e2e_request_latency_seconds",
    "vllm:request_prompt_tokens",
    "vllm:request_generation_tokens",
}


@dataclass
class MetricsSnapshot:
    ts: float
    scalars: dict[str, float] = field(default_factory=dict)
    hist_sums: dict[str, float] = field(default_factory=dict)
    hist_counts: dict[str, float] = field(default_factory=dict)


def _auth_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}


def _matches_model_filter(labels: str | None, model_filter: str | None) -> bool:
    if not model_filter:
        return True
    if not labels:
        return False
    return f'model_name="{model_filter}"' in labels


async def fetch_snapshot(
    client: httpx.AsyncClient,
    model_filter: str | None = None,
) -> MetricsSnapshot | None:
    try:
        resp = await client.get(METRICS_URL, headers=_auth_headers(), timeout=5.0)
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        logger.warning("Failed to scrape vLLM metrics from %s: %s", METRICS_URL, exc)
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
    start: MetricsSnapshot,
    end: MetricsSnapshot,
    metric: str,
    scale: float = 1.0,
) -> float | None:
    d_sum = end.hist_sums.get(metric, 0.0) - start.hist_sums.get(metric, 0.0)
    d_cnt = end.hist_counts.get(metric, 0.0) - start.hist_counts.get(metric, 0.0)
    return (d_sum / d_cnt) * scale if d_cnt > 0 else None


def _preemptions_value(snap: MetricsSnapshot) -> float:
    if "vllm:num_preemptions_total" in snap.scalars:
        return snap.scalars["vllm:num_preemptions_total"]
    return snap.scalars.get("vllm:num_preemptions", 0.0)


def _kv_pct(snap: MetricsSnapshot) -> float | None:
    val = snap.scalars.get("vllm:kv_cache_usage_perc")
    return val * 100.0 if val is not None else None


def load_metrics_csv(csv_path: Path) -> list[dict]:
    rows: list[dict] = []
    with csv_path.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            raw_epoch = r.get("ts_epoch", "")
            try:
                ts_epoch = float(raw_epoch) if raw_epoch not in ("", None) else None
            except ValueError:
                ts_epoch = None

            parsed: dict[str, object] = {
                "timestamp": r.get("timestamp_utc") or r.get("timestamp", ""),
                "ts_epoch": ts_epoch,
            }
            for k, v in r.items():
                if k in ("timestamp", "timestamp_utc", "ts_epoch"):
                    continue
                try:
                    parsed[k] = float(v) if v not in ("", None) else None
                except ValueError:
                    parsed[k] = None
            rows.append(parsed)
    return rows


def load_request_sizes(log_path: Path | None) -> tuple[list[float], list[float]]:
    prompts, gens = [], []
    if not log_path or not log_path.exists():
        return prompts, gens
    with log_path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("prompt_tokens") is not None:
                prompts.append(float(rec["prompt_tokens"]))
            elif rec.get("approx_prompt_tokens") is not None:
                prompts.append(float(rec["approx_prompt_tokens"]))
            if rec.get("completion_tokens") is not None:
                gens.append(float(rec["completion_tokens"]))
            elif rec.get("tokens") is not None:
                gens.append(float(rec["tokens"]))
    return prompts, gens


def plot_from_csv(
    metrics_rows: list[dict],
    summary: dict,
    req_log: Path | None,
    out_png: Path,
) -> None:
    x = list(range(len(metrics_rows)))
    kv_pct = [
        (r.get("vllm:kv_cache_usage_perc") * 100.0)
        if isinstance(r.get("vllm:kv_cache_usage_perc"), (int, float))
        else None
        for r in metrics_rows
    ]
    preempts = [
        r.get("vllm:num_preemptions_total")
        if r.get("vllm:num_preemptions_total") is not None
        else r.get("vllm:num_preemptions")
        for r in metrics_rows
    ]
    waiting = [r.get("vllm:num_requests_waiting") for r in metrics_rows]
    running = [r.get("vllm:num_requests_running") for r in metrics_rows]

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("KV Cache Exhaustion & Preemptions (Locust + vLLM /metrics)", fontsize=12)

    ax = axes[0, 0]
    ax.plot(x, kv_pct, label="KV Cache %")
    ax.axhline(90, linestyle="--", linewidth=1, label="90% Threshold")
    ax.set_title("KV Cache Usage")
    ax.set_ylabel("%")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    ax = axes[0, 1]
    ax.plot(x, preempts, label="Preemptions")
    ax.set_title("Preemptions")
    ax.set_ylabel("Count")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 0]
    ax.plot(x, running, label="Running")
    ax.plot(x, waiting, label="Waiting")
    ax.set_title("Scheduler Queue Depth")
    ax.set_xlabel("Sample")
    ax.set_ylabel("Requests")
    ax.legend(loc="best")
    ax.grid(True, alpha=0.3)

    ax = axes[1, 1]
    prompts, gens = load_request_sizes(req_log)
    if prompts or gens:
        if prompts:
            ax.hist(prompts, bins=15, alpha=0.7, label="Prompt Tokens")
        if gens:
            ax.hist(gens, bins=15, alpha=0.7, label="Completion Tokens")
        ax.set_title("Request-Size Distribution (Locust Log)")
        ax.set_xlabel("Tokens")
        ax.legend(loc="best")
    else:
        lines = [f"{k}: {v}" for k, v in summary.items()]
        ax.axis("off")
        ax.text(
            0.02,
            0.95,
            "Window Summary\n" + "\n".join(lines),
            va="top",
            family="monospace",
            fontsize=9,
        )
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)
    print(f"Saved plot to {out_png}")


async def watch_window(
    duration_s: float,
    summary_out: Path,
    model_filter: str | None = None,
) -> dict:
    async with httpx.AsyncClient() as client:
        start = await fetch_snapshot(client, model_filter=model_filter)
        if start is None:
            raise RuntimeError(f"Failed initial metrics snapshot from {METRICS_URL}")
        await asyncio.sleep(duration_s)
        end = await fetch_snapshot(client, model_filter=model_filter)
        if end is None:
            raise RuntimeError(f"Failed final metrics snapshot from {METRICS_URL}")

    kv_start = _kv_pct(start)
    kv_end = _kv_pct(end)
    preempt_start = _preemptions_value(start)
    preempt_end = _preemptions_value(end)

    summary = {
        "model_filter": model_filter,
        "kv_cache_pct_start": kv_start,
        "kv_cache_pct_end": kv_end,
        "kv_cache_pct_delta": (
            (kv_end - kv_start) if (kv_start is not None and kv_end is not None) else None
        ),
        "preemptions_start": preempt_start,
        "preemptions_end": preempt_end,
        "preemptions_delta": preempt_end - preempt_start,
        "ttft_mean_ms": _hist_delta_mean(start, end, "vllm:time_to_first_token_seconds", 1000.0),
        "tpot_mean_ms": _hist_delta_mean(start, end, "vllm:request_time_per_output_token_seconds", 1000.0),
        "itl_mean_ms": _hist_delta_mean(start, end, "vllm:inter_token_latency_seconds", 1000.0),
        "e2e_mean_ms": _hist_delta_mean(start, end, "vllm:e2e_request_latency_seconds", 1000.0),
        "prompt_tokens_mean": _hist_delta_mean(start, end, "vllm:request_prompt_tokens", 1.0),
        "gen_tokens_mean": _hist_delta_mean(start, end, "vllm:request_generation_tokens", 1.0),
    }
    summary_out.parent.mkdir(parents=True, exist_ok=True)
    summary_out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("Window summary:", json.dumps(summary, indent=2))
    return summary


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    parser = argparse.ArgumentParser()
    parser.add_argument("--metrics-csv", type=Path, default=Path("results/vllm_metrics.csv"))
    parser.add_argument("--requests-jsonl", type=Path, default=None)
    parser.add_argument("--summary-out", type=Path, default=Path("results/kv_window_summary.json"))
    parser.add_argument("--plot", type=Path, default=Path("results/kv_cache_exhaustion.png"))
    parser.add_argument("--watch-seconds", type=float, default=0.0, help="If >0, capture start/end histogram deltas")
    parser.add_argument("--model-label", default=None, help="Optional model_name label filter for /metrics")
    args = parser.parse_args()

    summary: dict = {}
    if args.watch_seconds > 0:
        summary = asyncio.run(
            watch_window(args.watch_seconds, args.summary_out, model_filter=args.model_label)
        )
    elif args.summary_out.exists():
        summary = json.loads(args.summary_out.read_text(encoding="utf-8"))

    rows = load_metrics_csv(args.metrics_csv) if args.metrics_csv.exists() else []
    plot_from_csv(rows, summary, args.requests_jsonl, args.plot)


if __name__ == "__main__":
    main()