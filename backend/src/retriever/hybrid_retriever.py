import os
from dotenv import load_dotenv
from src.graph.neo4j_builder import Neo4jGraphBuilder
from src.vector.qdrant_builder import QdrantVectorBuilder

load_dotenv()


class HybridContextRetriever:

    def __init__(
        self,
        collection_name: str = "codebase_chunks",
        session_id: str = "default",
        vector_builder: QdrantVectorBuilder = None,
    ):
        if vector_builder:
            self.vector_builder = vector_builder
        else:
            self.vector_builder = QdrantVectorBuilder()
        self.collection_name = collection_name
        self.session_id = session_id
        self.graph_builder = Neo4jGraphBuilder()

    def close(self):
        """Closes connections for both graph and vector databases."""
        self.graph_builder.close()
        self.vector_builder.close()

    def get_graph_context_for_entity(self, entity_name: str, file_path: str = None) -> dict:
        """Queries Neo4j for graph context using the schema neo4j_builder.py actually writes:
        (:File)-[:CONTAINS]->(:CodeEntity) and (:CodeEntity)-[:CALLS]->(:CodeEntity).

        Scoped entirely to self.session_id, matching neo4j_builder.py's session-isolation
        scheme - two sessions sharing this same Neo4j database never see each other's data.

        Returns sibling classes in the same file, plus what this entity calls and
        what calls it. (Note: no :IMPORTS relationships or :Import/:Class nodes are
        ever written to the graph, so that data can't be queried back from here -
        raw import strings only exist in the Qdrant payload/content.)
        """
        # entity_id matches the id scheme used when nodes are created in neo4j_builder.py
        entity_id = f"{file_path}::{entity_name}" if file_path and entity_name else None

        cypher_query = """
        OPTIONAL MATCH (f:File {path: $file_path, session_id: $session_id})
        OPTIONAL MATCH (f)-[:CONTAINS]->(sibling:CodeEntity {session_id: $session_id})
        WHERE sibling.type = 'class' AND sibling.name <> $entity_name
        OPTIONAL MATCH (e:CodeEntity {id: $entity_id, session_id: $session_id})
        OPTIONAL MATCH (e)-[:CALLS]->(callee:CodeEntity {session_id: $session_id})
        OPTIONAL MATCH (caller:CodeEntity {session_id: $session_id})-[:CALLS]->(e)
        RETURN head(collect(DISTINCT f.path)) AS resolved_file_path,
               collect(DISTINCT sibling.name) AS sibling_classes,
               collect(DISTINCT callee.name) AS calls,
               collect(DISTINCT caller.name) AS called_by
        """
        params = {
            "file_path": file_path,
            "entity_name": entity_name,
            "entity_id": entity_id,
            "session_id": self.session_id,
        }

        try:
            with self.graph_builder.driver.session() as session:
                result = session.run(cypher_query, **params).single()
                if result:
                    return {
                        "file_path": result["resolved_file_path"] or file_path,
                        "sibling_classes": [c for c in result["sibling_classes"] if c],
                        "calls": [c for c in result["calls"] if c],
                        "called_by": [c for c in result["called_by"] if c],
                    }
        except Exception as e:
            print(f"⚠️ Graph retrieval warning in hybrid retriever: {e}")

        return {"file_path": file_path, "sibling_classes": [], "calls": [], "called_by": []}

    def retrieve(self, query: str, top_k: int = 3) -> list[dict]:
        """Combines vector similarity search results with multi-language Neo4j graph context."""
        # 1. Fetch top semantic matches from Qdrant, scoped to this session's collection
        vector_hits = self.vector_builder.search_similar(query, collection_name=self.collection_name, limit=top_k)

        # Force fetching README/overview documentation if missing from top semantic hits
        has_readme = any("readme" in hit.get("file_path", "").lower() for hit in vector_hits)
        if not has_readme:
            readme_hits = self.vector_builder.search_similar(
                "README project overview documentation", collection_name=self.collection_name, limit=2
            )
            vector_hits.extend(readme_hits)

        hybrid_results = []

        # 2. Enrich each hit with multi-language graph structure from Neo4j
        for hit in vector_hits:
            entity_name = hit.get("name")
            file_path = hit.get("file_path")
            graph_info = self.get_graph_context_for_entity(entity_name, file_path=file_path)

            hybrid_results.append(
                {
                    "vector_score": round(hit.get("score", 0.0), 4),
                    "entity_name": entity_name,
                    "type": hit.get("type"),
                    "file_path": graph_info["file_path"] or file_path,
                    "sibling_classes": graph_info["sibling_classes"],
                    "calls": graph_info["calls"],
                    "called_by": graph_info["called_by"],
                    "content": hit.get("content", ""),
                }
            )

        return hybrid_results