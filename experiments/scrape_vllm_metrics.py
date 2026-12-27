# Since dcgm-exporter can be limited on DGX Spark's unified memory, this polls
# vLLM's /metrics directly into a CSV while your tests run.

import argparse
import csv
import os
import re
import time
from datetime import datetime, timezone
from pathlib import Path
import httpx

DEFAULT_METRICS_URL = os.getenv("VLLM_METRICS_URL", "http://localhost:8000/metrics")
DEFAULT_OUT_CSV = os.getenv("METRICS_CSV", "results/vllm_metrics.csv")
DEFAULT_API_KEY = os.getenv("VLLM_API_KEY", "")

KEYS = (
    "vllm:kv_cache_usage_perc",
    "vllm:num_preemptions",
    "vllm:num_preemptions_total",
    "vllm:num_requests_waiting",
    "vllm:num_requests_running",
)

SAMPLE_RE = re.compile(r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([0-9eE.+\-]+|NaN|Inf|-Inf)$")


def parse_metrics(text: str) -> dict[str, float]:
    buckets: dict[str, list[float]] = {k: [] for k in KEYS}
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = SAMPLE_RE.match(line)
        if not m:
            continue
        name, raw_val = m.group(1), m.group(2)
        if name not in buckets:
            continue
        try:
            val = float(raw_val)
        except ValueError:
            continue
        buckets[name].append(val)

    snap: dict[str, float] = {}
    for k, vals in buckets.items():
        if not vals:
            continue
        # Counters/totals are summed across series; gauges use max as a conservative pressure signal.
        if k.endswith("_total") or "preemptions" in k:
            snap[k] = sum(vals)
        else:
            snap[k] = max(vals)
    return snap


def main(metrics_url: str, out_csv: Path, interval: float, api_key: str) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}

    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        # writer.writerow(["timestamp", *KEYS])
        writer.writerow(["timestamp_utc", "ts_epoch", *KEYS])
        print(f"Polling {metrics_url} -> {out_csv} every {interval}s (Ctrl+C to stop)")

        with httpx.Client(timeout=5.0, headers=headers) as client:
            try:
                while True:
                    # ts = time.strftime("%Y-%m-%dT%H:%M:%S")
                    now_dt = datetime.now(timezone.utc)
                    ts = now_dt.isoformat(timespec="seconds")
                    ts_epoch = f"{now_dt.timestamp():.3f}"
                    try:
                        resp = client.get(metrics_url)
                        resp.raise_for_status()
                        m = parse_metrics(resp.text)
                        # writer.writerow([ts, *(m.get(k, "") for k in KEYS)])
                        writer.writerow([ts, ts_epoch, *(m.get(k, "") for k in KEYS)])
                        f.flush()
                    except httpx.HTTPError as e:
                        print(f"[{ts}] scrape error: {e}")
                    time.sleep(interval)
            except KeyboardInterrupt:
                print(f"\nStopped. Telemetry saved to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", default=DEFAULT_METRICS_URL)
    parser.add_argument("--out", type=Path, default=Path(DEFAULT_OUT_CSV))
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--api-key", default=DEFAULT_API_KEY)
    args = parser.parse_args()
    main(args.url, args.out, args.interval, args.api_key)