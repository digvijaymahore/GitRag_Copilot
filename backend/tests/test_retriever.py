import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.graph.neo4j_builder import Neo4jGraphBuilder
from src.parser.repo_scanner import scan_repository
from src.retriever.hybrid_retriever import HybridContextRetriever
from src.vector.qdrant_builder import QdrantVectorBuilder


def test_hybrid_retriever():
    print("\n--- Testing Hybrid Context Retriever ---")

    # 1. Populate both databases with fresh AST data
    src_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
    repo_data = scan_repository(src_dir)

    print("🔄 Syncing graph and vector databases...")
    graph = Neo4jGraphBuilder()
    graph.clear_database()
    graph.ingest_repo_data(repo_data)
    graph.close()

    vector = QdrantVectorBuilder(collection_name="test_codebase")
    vector.ingest_repo_data(repo_data)

    # 2. Execute Hybrid Query using the active vector_builder
    retriever = HybridContextRetriever(
        collection_name="test_codebase", vector_builder=vector
    )
    query = "scan repository files"
    print(f"🔍 Executing Hybrid Query: '{query}'")

    results = retriever.retrieve(query, top_k=3)
    retriever.close()

    print("\n--- Hybrid Query Results (Vector + Graph) ---")
    for idx, hit in enumerate(results, start=1):
        entity_name = hit.get('entity_name') or hit.get('name') or 'unknown'
        print(f"  {idx}. Entity: '{entity_name}'")
        print(f"     ├── Similarity Score: {hit['vector_score']}")
        print(f"     ├── File Location: {hit['file_path']}")
        print(f"     └── Sibling Classes: {hit['sibling_classes']}")

    assert len(results) > 0
    print("✅ Hybrid Context Retriever working successfully!")


if __name__ == "__main__":
    test_hybrid_retriever()