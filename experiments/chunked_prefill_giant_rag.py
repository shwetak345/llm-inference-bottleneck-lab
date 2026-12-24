# Compares a single giant-RAG prompt's streaming TTFT, TPOT, and total latency
# against vLLM (run once with chunked prefill off, then on, using --label).

import argparse
import csv
import json
import os
import time
from pathlib import Path
import httpx

URL = os.getenv("VLLM_URL", "http://localhost:8000/v1/chat/completions")
MODEL = os.getenv("MODEL_NAME", "meta-llama/Llama-3.1-8B-Instruct")
API_KEY = os.getenv("VLLM_API_KEY", "")


def run_probe(repeats: int, max_tokens: int, repeats_rag: int, label: str, out_csv: Path) -> None:
    headers = {"Authorization": f"Bearer {API_KEY}"} if API_KEY else {}
    huge_rag = "Runbook entry: verify RDMA link counters before scaling. " * repeats_rag
    prompt = f"{huge_rag}\nSummarize in 3 bullets."

    rows: list[dict] = []
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        for run_idx in range(1, repeats + 1):
            payload = {
                "model": MODEL,
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "stream": True,
            }
            t0 = time.perf_counter()
            first_tok_t = None
            last_tok_t = None
            tokens = 0
            status = 0

            with client.stream("POST", URL, headers=headers, json=payload) as r:
                status = r.status_code
                r.raise_for_status()
                for line in r.iter_lines():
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
                        last_tok_t = now
                        tokens += 1

            total_ms = (time.perf_counter() - t0) * 1000
            ttft_ms = ((first_tok_t - t0) * 1000) if first_tok_t else None
            tpot_ms = (
                ((last_tok_t - first_tok_t) * 1000 / (tokens - 1))
                if (first_tok_t and last_tok_t and tokens > 1)
                else None
            )

            ttft_str = f"{ttft_ms:.1f}ms" if ttft_ms is not None else "n/a"
            tpot_str = f"{tpot_ms:.1f}ms" if tpot_ms is not None else "n/a"
            print(f"[{label}] run={run_idx} status={status} tokens={tokens} ttft={ttft_str} tpot={tpot_str} total={total_ms:.1f}ms")

            rows.append({
                "label": label,
                "run": run_idx,
                "status": status,
                "tokens": tokens,
                "ttft_ms": ttft_ms,
                "tpot_ms": tpot_ms,
                "total_ms": total_ms,
            })

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_header = not out_csv.exists()
    with out_csv.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["label", "run", "status", "tokens", "ttft_ms", "tpot_ms", "total_ms"])
        if write_header:
            writer.writeheader()
        writer.writerows(rows)
    print(f"Appended results to {out_csv}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", default="default", help="e.g. chunked_off or chunked_on_8192")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--rag-repeats", type=int, default=1800)
    parser.add_argument("--max-tokens", type=int, default=120)
    parser.add_argument("--out", type=Path, default=Path("results/chunked_prefill.csv"))
    args = parser.parse_args()
    run_probe(args.repeats, args.max_tokens, args.rag_repeats, args.label, args.out)


"""
How to Run the Comparison
On the DGX Spark host, start vLLM with chunked prefill disabled (baseline), then run from your Windows .venv:

PowerShell
python experiments/chunked_prefill_giant_rag.py --label chunked_off --repeats 3
Restart vLLM with --enable-chunked-prefill --max-num-batched-tokens 8192, then run:

PowerShell
python experiments/chunked_prefill_giant_rag.py --label chunked_on_8192 --repeats 3

Quick syntax check:
PowerShell
python -m py_compile experiments/chunked_prefill_giant_rag.py

"""