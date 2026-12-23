import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = ROOT / "scripts" / "benchmark_retrieval.py"
CORPUS_PATH = ROOT / "benchmarks" / "golden_corpus.json"


def _load_benchmark_module():
    spec = importlib.util.spec_from_file_location("benchmark_retrieval", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_golden_corpus_is_well_formed_and_balanced() -> None:
    mod = _load_benchmark_module()
    corpus = mod.load_corpus(CORPUS_PATH)

    slugs = [d["slug"] for d in corpus["documents"]]
    assert len(slugs) >= 8
    assert len(slugs) == len(set(slugs)), "Document slugs must be unique"

    categories = set()
    for q in corpus["queries"]:
        assert q["query"].strip()
        assert q["expected_doc_slugs"]
        categories.add(q["category"])
        for slug in q["expected_doc_slugs"]:
            assert slug in slugs, f"Unknown slug referenced in query: {slug}"

    assert categories == {"lexical", "semantic", "hybrid"}


def test_extract_document_id_supports_flat_and_nested_shapes() -> None:
    mod = _load_benchmark_module()
    assert mod.extract_document_id({"id": "abc-123"}) == "abc-123"
    assert mod.extract_document_id({"document_id": "def-456"}) == "def-456"
    assert mod.extract_document_id({"document": {"id": "ghi-789"}}) == "ghi-789"


def test_format_markdown_report_renders_retrieval_and_cache_tables() -> None:
    mod = _load_benchmark_module()
    eval_data = {
        "top_k": 5,
        "hybrid_vs_vector_mrr_delta": 0.125,
        "hybrid_vs_keyword_mrr_delta": 0.25,
        "summaries": [
            {
                "mode": "vector",
                "hit_rate_at_k": 0.833,
                "mean_recall_at_k": 0.833,
                "mrr": 0.75,
                "mean_ndcg_at_k": 0.77,
                "avg_latency_ms": 145.2,
                "p95_latency_ms": 210.5,
            },
            {
                "mode": "hybrid",
                "hit_rate_at_k": 1.0,
                "mean_recall_at_k": 1.0,
                "mrr": 0.875,
                "mean_ndcg_at_k": 0.905,
                "avg_latency_ms": 152.0,
                "p95_latency_ms": 218.4,
            },
        ],
    }
    cache_stats = {
        "cold_ms": 920.0,
        "warm_avg_ms": 11.4,
        "warm_p95_ms": 14.2,
        "hits": 5,
        "warm_runs": 5,
        "speedup_x": 64.79,
    }

    md = mod.format_markdown_report(eval_data, cache_stats)
    assert "| `hybrid` | 1.000 | 1.000 | 0.875 |" in md
    assert "+0.1250" in md
    assert "64.8x" in md
    assert "5/5" in md
