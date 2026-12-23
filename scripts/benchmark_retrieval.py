import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import httpx

DEFAULT_CORPUS_PATH = Path("benchmarks/golden_corpus.json")
DEFAULT_OUTPUT_PATH = Path("benchmarks/latest_results.json")


def compute_percentile(values: list[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return round(ordered[0], 2)
    rank = (percentile / 100.0) * (len(ordered) - 1)
    low = math.floor(rank)
    high = math.ceil(rank)
    if low == high:
        return round(ordered[low], 2)
    weight = rank - low
    return round(ordered[low] * (1.0 - weight) + ordered[high] * weight, 2)


def load_corpus(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict) or "documents" not in data or "queries" not in data:
        raise ValueError("Corpus JSON must contain 'documents' and 'queries' keys.")
    return data


def extract_document_id(body: dict[str, Any]) -> str:
    doc_id = body.get("id") or body.get("document_id")
    if not doc_id and isinstance(body.get("document"), dict):
        doc_id = body["document"].get("id")
    if not doc_id:
        raise ValueError(f"Unable to extract document id from response: {body}")
    return str(doc_id)


def resolve_api_key(cli_key: str | None) -> str | None:
    if cli_key:
        return cli_key
    env_key = os.getenv("DOCINTEL_API_KEY")
    if env_key:
        return env_key
    env_keys = os.getenv("API_KEYS", "")
    for candidate in env_keys.split(","):
        cleaned = candidate.strip()
        if cleaned:
            return cleaned
    env_file = Path(".env")
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            stripped = line.strip()
            if stripped.startswith("API_KEYS="):
                raw_val = stripped.split("=", 1)[1].strip().strip('"').strip("'")
                first = raw_val.split(",")[0].strip()
                if first:
                    return first
    return None


def _request_with_rate_limit_wait(
    client: httpx.Client,
    method: str,
    url: str,
    *,
    json_body: dict[str, Any] | None = None,
) -> httpx.Response:
    for _ in range(3):
        res = client.request(method, url, json=json_body)
        if res.status_code != 429:
            return res
        wait_s = int(res.headers.get("Retry-After", "5"))
        print(f"Hit 429 on {url}; waiting {wait_s}s before retrying...")
        time.sleep(min(wait_s, 65))
    return res


def format_markdown_report(
    eval_data: dict[str, Any],
    cache_stats: dict[str, Any] | None = None,
) -> str:
    top_k = eval_data.get("top_k", 5)
    lines = [
        f"### Retrieval Benchmark (Top-{top_k})",
        "",
        "| Mode | Hit@K | Recall@K | MRR | nDCG@K | Avg Latency (ms) | p95 Latency (ms) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for s in eval_data.get("summaries", []):
        lines.append(
            f"| `{s['mode']}` | {s['hit_rate_at_k']:.3f} | {s['mean_recall_at_k']:.3f} | "
            f"{s['mrr']:.3f} | {s['mean_ndcg_at_k']:.3f} | "
            f"{s['avg_latency_ms']:.2f} | {s['p95_latency_ms']:.2f} |"
        )

    hv = eval_data.get("hybrid_vs_vector_mrr_delta")
    hk = eval_data.get("hybrid_vs_keyword_mrr_delta")
    lines.append("")
    if hv is not None and hk is not None:
        lines.append(
            f"- **MRR Lift (Hybrid vs. Vector):** `{hv:+.4f}` | "
            f"**(Hybrid vs. Keyword):** `{hk:+.4f}`"
        )

    if cache_stats:
        speedup = cache_stats.get("speedup_x")
        speedup_str = f"{speedup:.1f}x" if speedup is not None else "n/a"
        lines.extend(
            [
                "",
                "### Redis SHA-256 Cache Benchmark (`/api/v1/generate`, `temperature=0.0`)",
                "",
                "| Cold MISS (ms) | Warm Avg (ms) | Warm p95 (ms) | Cache HITs | Speedup |",
                "| :---: | :---: | :---: | :---: | :---: |",
                (
                    f"| {cache_stats['cold_ms']:.2f} | {cache_stats['warm_avg_ms']:.2f} | "
                    f"{cache_stats['warm_p95_ms']:.2f} | "
                    f"{cache_stats['hits']}/{cache_stats['warm_runs']} | {speedup_str} |"
                ),
            ]
        )

    return "\n".join(lines)


def run_cache_benchmark(client: httpx.Client, warm_runs: int) -> dict[str, Any]:
    nonce = int(time.time())
    payload = {
        "prompt": f"Reply with one short sentence defining Reciprocal Rank Fusion. [run:{nonce}]",
        "temperature": 0.0,
        "max_tokens": 48,
    }

    t0 = time.perf_counter()
    cold_res = _request_with_rate_limit_wait(client, "POST", "/api/v1/generate", json_body=payload)
    cold_res.raise_for_status()
    cold_ms = round((time.perf_counter() - t0) * 1000, 2)
    cold_header = cold_res.headers.get("X-Cache", "UNKNOWN")

    warm_latencies: list[float] = []
    hit_count = 0
    for _ in range(warm_runs):
        ts = time.perf_counter()
        res = _request_with_rate_limit_wait(client, "POST", "/api/v1/generate", json_body=payload)
        res.raise_for_status()
        warm_latencies.append(round((time.perf_counter() - ts) * 1000, 2))
        if res.headers.get("X-Cache") == "HIT":
            hit_count += 1

    warm_avg = round(sum(warm_latencies) / len(warm_latencies), 2) if warm_latencies else 0.0
    warm_p95 = compute_percentile(warm_latencies, 95.0)
    speedup_x = round(cold_ms / warm_p95, 2) if warm_p95 > 0 else None

    return {
        "cold_cache_header": cold_header,
        "cold_ms": cold_ms,
        "warm_runs": warm_runs,
        "hits": hit_count,
        "warm_avg_ms": warm_avg,
        "warm_p95_ms": warm_p95,
        "speedup_x": speedup_x,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark docintel-backend retrieval and cache.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--api-key", default=None)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--cache-runs", type=int, default=5)
    parser.add_argument("--skip-cache", action="store_true")
    parser.add_argument("--cleanup", action="store_true")
    args = parser.parse_args()

    corpus = load_corpus(args.corpus)
    api_key = resolve_api_key(args.api_key)
    headers = {"X-API-Key": api_key} if api_key else {}

    slug_to_doc_id: dict[str, str] = {}

    with httpx.Client(base_url=args.base_url, headers=headers, timeout=60.0) as client:
        ready = client.get("/api/v1/readyz")
        ready.raise_for_status()
        print(f"Target ready: {ready.json()}")

        print(f"Ingesting {len(corpus['documents'])} golden documents...")
        for doc in corpus["documents"]:
            res = _request_with_rate_limit_wait(
                client,
                "POST",
                "/api/v1/documents",
                json_body={"title": doc["title"], "content": doc["content"]},
            )
            res.raise_for_status()
            doc_id = extract_document_id(res.json())
            slug_to_doc_id[doc["slug"]] = doc_id

            # Idempotently backfill embeddings if EMBED_ON_INGEST=false
            backfill = _request_with_rate_limit_wait(
                client, "POST", f"/api/v1/documents/{doc_id}/embed"
            )
            backfill.raise_for_status()

        cases = [
            {
                "query": q["query"],
                "expected_document_ids": [slug_to_doc_id[s] for s in q["expected_doc_slugs"]],
            }
            for q in corpus["queries"]
        ]

        print(f"Running /api/v1/eval/retrieval across {len(cases)} queries...")
        eval_res = _request_with_rate_limit_wait(
            client,
            "POST",
            "/api/v1/eval/retrieval",
            json_body={
                "cases": cases,
                "top_k": args.top_k,
                "modes": ["vector", "keyword", "hybrid"],
            },
        )
        eval_res.raise_for_status()
        eval_data = eval_res.json()

        cache_stats = None
        if not args.skip_cache:
            print(f"Running Redis cache benchmark (1 cold + {args.cache_runs} warm)...")
            cache_stats = run_cache_benchmark(client, warm_runs=args.cache_runs)

        if args.cleanup:
            print("Cleaning up benchmark documents...")
            for doc_id in slug_to_doc_id.values():
                del_res = _request_with_rate_limit_wait(
                    client, "DELETE", f"/api/v1/documents/{doc_id}"
                )
                del_res.raise_for_status()

    report_md = format_markdown_report(eval_data, cache_stats)
    print("\n" + report_md + "\n")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(
            {
                "base_url": args.base_url,
                "doc_count": len(corpus["documents"]),
                "query_count": len(corpus["queries"]),
                "retrieval_eval": eval_data,
                "cache_benchmark": cache_stats,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved full JSON artifact to {args.output}")


if __name__ == "__main__":
    main()
