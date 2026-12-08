import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.graph.neo4j_builder import Neo4jGraphBuilder
from src.parser.repo_scanner import scan_repository


def test_graph_builder():
    print("\n--- Testing Graph Builder with Neo4j AuraDB ---")

    # 1. Scan codebase
    src_dir = os.path.abspath(
        os.path.join(os.path.dirname(__file__), "..", "src")
    )
    repo_data = scan_repository(src_dir)

    # 2. Ingest into Neo4j
    builder = Neo4jGraphBuilder()
    try:
        print("🧹 Clearing old database nodes...")
        builder.clear_database()

        print("🚀 Ingesting AST metadata into Neo4j...")
        builder.ingest_repo_data(repo_data)

        # 3. Verify node creation in Neo4j
        with builder.driver.session() as session:
            node_count = session.run("MATCH (n) RETURN count(n) AS total").single()["total"]
            rel_count = session.run("MATCH ()-[r]->() RETURN count(r) AS total").single()["total"]

        print(f"✅ Ingestion Complete! Created {node_count} nodes and {rel_count} relationships in Neo4j AuraDB.")
        assert node_count > 0
    finally:
        builder.close()


if __name__ == "__main__":
    test_graph_builder()