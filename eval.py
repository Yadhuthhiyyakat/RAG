"""Evaluate retrieval hit-rate@k against question/expected-source pairs."""

import argparse
import json
from pathlib import Path
import sys

import config
from retrieval import EmptyDatabaseError, RetrievedChunk, retrieve

DEFAULT_DATASET = config.BASE_DIR / "eval_set.json"


def is_match(chunk: RetrievedChunk, expected_source: str, expected_page: int | None) -> bool:
    """Return True if chunk matches expected_source and (when given) expected_page."""
    source_ok = chunk.source == expected_source or chunk.source.endswith(f"/{expected_source}")
    page_ok = expected_page is None or chunk.page == int(expected_page)
    return source_ok and page_ok


def evaluate(dataset_path: Path, top_k: int) -> None:
    """Run retrieval over dataset_path and print per-query results plus hit-rate@k."""
    if not dataset_path.exists():
        raise FileNotFoundError(f"Evaluation dataset not found: {dataset_path}")

    cases = json.loads(dataset_path.read_text(encoding="utf-8"))
    if not cases:
        print("Evaluation dataset is empty.")
        return

    print(
        f"Evaluating {len(cases)} queries "
        f"(top_k={top_k}, chunk_size={config.CHUNK_SIZE}, overlap={config.CHUNK_OVERLAP})\n"
    )

    hits = 0
    rr_sum = 0.0
    for idx, item in enumerate(cases, start=1):
        question = item["question"]
        expected_source = item["expected_source"]
        expected_page = item.get("expected_page")

        chunks = retrieve(question, top_k=top_k)
        hit_rank = next(
            (r for r, c in enumerate(chunks, start=1) if is_match(c, expected_source, expected_page)),
            None,
        )

        target = f"[{expected_source} p{expected_page}]" if expected_page else f"[{expected_source}]"
        if hit_rank is not None:
            hits += 1
            rr_sum += 1.0 / hit_rank
            print(f"[{idx:02d}] PASS (rank {hit_rank}) -> {target} | {question}")
        else:
            got = ", ".join(f"[{c.source} p{c.page}]" for c in chunks) or "none"
            print(f"[{idx:02d}] FAIL (expected {target}, got {got}) | {question}")

    total = len(cases)
    hit_rate = (hits / total) * 100.0
    mrr = rr_sum / total
    print(f"\nHit-rate@{top_k}: {hits}/{total} ({hit_rate:.1f}%)")
    print(f"MRR@{top_k}:      {mrr:.3f}")


def main() -> None:
    """Parse CLI arguments and run the retrieval evaluation."""
    parser = argparse.ArgumentParser(description="Measure retrieval hit-rate@k on eval_set.json.")
    parser.add_argument("--dataset", type=Path, default=DEFAULT_DATASET, help="Path to eval JSON file.")
    parser.add_argument("--top-k", type=int, default=config.TOP_K, help="Chunks to retrieve per query.")
    args = parser.parse_args()

    try:
        evaluate(args.dataset, args.top_k)
    except (EmptyDatabaseError, FileNotFoundError, RuntimeError, KeyError, json.JSONDecodeError) as err:
        print(f"Error: {err}", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
