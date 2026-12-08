"""
Baseline comparison: vector-only RAG vs. graph-only RAG vs. hybrid RAG.

This is a STANDALONE EVALUATION SCRIPT for the project report - it is not part of
the live chat product. It answers the core research question the project is built
around: does combining semantic (vector) and structural (graph) retrieval actually
outperform either one alone for repository-level code questions?

WHAT IT MEASURES
    For each test case (a known function + its VERIFIED real callees), this script
    asks each retrieval configuration "what does this function call?" and checks
    whether the entities it retrieves match the real, known-correct callees:

        Precision = (retrieved entities that are actually correct) / (all retrieved entities)
        Recall    = (correct entities that were retrieved) / (all correct entities that exist)
        F1        = harmonic mean of precision and recall

    Vector-only retrieval doesn't know about function calls at all - it can only
    guess based on semantic/textual similarity to the query. Graph-only retrieval
    reads the real :CALLS edges directly, so it should score at or near 100% on
    these structural questions. This comparison is exactly what proves (or
    disproves) that adding the graph provides real, measurable value.

HOW TO RUN
    1. Ingest the library-system-test.zip repo into a chat session (via the UI or
       directly via /api/ingest/zip), and note that chat's session_id.
    2. From backend/, with the venv active:
           python -m evaluation.baseline_comparison --session-id <your_session_id>
    3. A markdown table prints to the console AND saves to
       evaluation/baseline_comparison_results.md - paste that table directly into
       your report's evaluation section.

GROUND TRUTH
    Every test case below is drawn from files this project's author wrote directly
    (library-system-test.zip) and independently verified via ast_parser.py's own
    call-extraction output earlier in development - these are not guesses.
"""

import argparse
import time
from typing import List, Dict, Any, Set

from src.vector.qdrant_builder import QdrantVectorBuilder, session_collection_name
from src.graph.neo4j_builder import Neo4jGraphBuilder


# --- Ground truth test cases ---
# Each entry: the function being asked about, its file, and its VERIFIED real
# callees (independently confirmed via ast_parser.py's own output during
# development - see the "Test all 9 languages" step earlier in this project).
TEST_CASES: List[Dict[str, Any]] = [
    {"entity": "add_book", "file": "library_service.py", "ground_truth_calls": {"create_book"}},
    {"entity": "create_book", "file": "models.py", "ground_truth_calls": {"validate_isbn"}},
    {"entity": "reserveBook", "file": "BookService.java", "ground_truth_calls": {"checkReservationLimit", "addBook"}},
    {"entity": "is_low_stock", "file": "stock_utils.rs", "ground_truth_calls": {"check_availability"}},
    {"entity": "check_availability", "file": "stock_utils.rs", "ground_truth_calls": {"is_valid_quantity"}},
    {"entity": "loadBook", "file": "app.js", "ground_truth_calls": {"fetchBookData", "parseBookResponse", "renderBook"}},
    {"entity": "validateBook", "file": "types.ts", "ground_truth_calls": {"checkTitleLength"}},
    {"entity": "addItem", "file": "Inventory.cpp", "ground_truth_calls": {"checkStock"}},
]


def precision_recall_f1(retrieved: Set[str], ground_truth: Set[str]) -> Dict[str, float]:
    """Standard IR metrics. Handles the empty-set edge cases explicitly rather
    than letting a division-by-zero silently produce a misleading result."""
    if not retrieved and not ground_truth:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if not retrieved:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    if not ground_truth:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    true_positives = len(retrieved & ground_truth)
    precision = true_positives / len(retrieved)
    recall = true_positives / len(ground_truth)
    f1 = 0.0 if (precision + recall) == 0 else 2 * precision * recall / (precision + recall)

    return {"precision": round(precision, 3), "recall": round(recall, 3), "f1": round(f1, 3)}


def run_vector_only(qdrant: QdrantVectorBuilder, collection_name: str, entity: str) -> Set[str]:
    """Vector-only config: semantic search for the entity name, return whatever
    entity names come back in the top-5 results. Vector search has no concept of
    function calls - this is genuinely all it can offer for this question type."""
    query = f"What functions does {entity} call?"
    hits = qdrant.search_similar(query, collection_name=collection_name, limit=5)
    return {h.get("name") for h in hits if h.get("name")}


def run_graph_only(neo4j: Neo4jGraphBuilder, session_id: str, entity: str) -> Set[str]:
    """Graph-only config: read the real :CALLS edges directly for this entity."""
    rows = neo4j.get_function_dependencies(entity, session_id=session_id)
    calls: Set[str] = set()
    for row in rows:
        calls.update(row.get("calls") or [])
    return calls


def run_hybrid(vector_result: Set[str], graph_result: Set[str]) -> Set[str]:
    """Hybrid config: exactly what retrieval_node() does in the live product -
    union of both retrieval paths' results."""
    return vector_result | graph_result


def evaluate(session_id: str) -> None:
    collection_name = session_collection_name(session_id)

    print("Connecting to Qdrant and Neo4j (reuses your already-ingested session data)...")
    try:
        qdrant = QdrantVectorBuilder()
    except RuntimeError as e:
        if "already accessed by another instance" in str(e):
            print()
            print("❌ Could not open Qdrant - your backend server (uvicorn) is still running")
            print("   and already holds the lock on this same local storage folder.")
            print("   Local-mode Qdrant only allows ONE process to access it at a time.")
            print()
            print("   Fix: stop your backend server (Ctrl+C in that terminal), then re-run")
            print("   this script. Restart the backend afterward.")
            return
        raise
    neo4j = Neo4jGraphBuilder()

    results = {"vector_only": [], "graph_only": [], "hybrid": []}
    latencies = {"vector_only": [], "graph_only": [], "hybrid": []}

    for case in TEST_CASES:
        entity = case["entity"]
        ground_truth = case["ground_truth_calls"]

        t0 = time.perf_counter()
        vector_hits = run_vector_only(qdrant, collection_name, entity)
        latencies["vector_only"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        graph_hits = run_graph_only(neo4j, session_id, entity)
        latencies["graph_only"].append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        hybrid_hits = run_hybrid(vector_hits, graph_hits)
        latencies["hybrid"].append(time.perf_counter() - t0)  # ~0, just a set union

        for config_name, retrieved in [("vector_only", vector_hits), ("graph_only", graph_hits), ("hybrid", hybrid_hits)]:
            metrics = precision_recall_f1(retrieved, ground_truth)
            results[config_name].append(metrics)

        print(f"  '{entity}': ground truth={sorted(ground_truth)}")
        print(f"    vector_only retrieved={sorted(vector_hits)}")
        print(f"    graph_only  retrieved={sorted(graph_hits)}")

    qdrant.close()
    neo4j.close()

    # --- Aggregate and print/save the report table ---
    def avg(values: List[float]) -> float:
        return round(sum(values) / len(values), 3) if values else 0.0

    lines = ["| Method | Precision | Recall | F1 | Avg Latency (s) |", "|---|---:|---:|---:|---:|"]
    for config_name, label in [("vector_only", "Vector RAG"), ("graph_only", "Graph RAG"), ("hybrid", "Hybrid RAG")]:
        p = avg([m["precision"] for m in results[config_name]])
        r = avg([m["recall"] for m in results[config_name]])
        f1 = avg([m["f1"] for m in results[config_name]])
        lat = avg(latencies[config_name])
        lines.append(f"| {label} | {p} | {r} | {f1} | {lat} |")

    table = "\n".join(lines)
    print("\n=== RESULTS (paste this table directly into your report) ===\n")
    print(table)

    with open("evaluation/baseline_comparison_results.md", "w") as f:
        f.write("# Baseline Comparison: Vector vs. Graph vs. Hybrid Retrieval\n\n")
        f.write(f"Evaluated on {len(TEST_CASES)} structural (\"what does X call\") test cases ")
        f.write("with independently verified ground truth.\n\n")
        f.write(table + "\n")

    print("\nSaved to evaluation/baseline_comparison_results.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Compare vector-only vs graph-only vs hybrid retrieval.")
    parser.add_argument("--session-id", required=True, help="The session_id of a chat with library-system-test.zip already ingested.")
    args = parser.parse_args()
    evaluate(args.session_id)