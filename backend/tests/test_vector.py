import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.parser.repo_scanner import scan_repository
from src.vector.qdrant_builder import QdrantVectorBuilder


def test_vector_builder():
    print("\n--- Testing Vector Builder with Qdrant Local ---")

    # 1. Scan codebase
    src_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
    repo_data = scan_repository(src_dir)

    # 2. Ingest into Qdrant
    builder = QdrantVectorBuilder(collection_name="test_codebase")
    print("🚀 Ingesting code chunks into Qdrant local storage...")
    builder.ingest_repo_data(repo_data)

    # 3. Perform similarity query test
    query = "function scan repository"
    print(f"🔍 Searching Qdrant for similar chunks to: '{query}'")
    results = builder.search_similar(query, limit=3)

    print("\n--- Top Similarity Results ---")
    for idx, hit in enumerate(results, start=1):
        print(f"  {idx}. [Score: {hit['score']:.4f}] {hit['file_path']} -> {hit['name']} ({hit['type']})")

    assert len(results) > 0
    print("✅ Qdrant Vector Builder working successfully!")


if __name__ == "__main__":
    test_vector_builder()