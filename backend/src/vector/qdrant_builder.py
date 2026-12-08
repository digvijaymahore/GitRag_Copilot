import os
import uuid
from typing import List, Dict, Any
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sentence_transformers import SentenceTransformer

load_dotenv()


def session_collection_name(session_id: str) -> str:
    """Canonical mapping from a chat session_id to its Qdrant collection name.
    Defined in exactly one place so every caller (main.py, gitrag_pipeline.py, tests)
    stays in sync - a mismatch here would silently point two different session_ids at
    two different collection names, breaking isolation in a very confusing way."""
    return f"session_{session_id}"


def chunk_markdown(content: str, file_path: str, max_chunk_size: int = 800) -> List[Dict[str, Any]]:
    """Splits markdown content into semantic chunks based on headings or max character limits."""
    chunks = []
    lines = content.splitlines()
    
    current_chunk = []
    current_size = 0
    section_name = "Overview"

    for line in lines:
        if line.startswith("#"):
            if current_chunk:
                chunk_text = "\n".join(current_chunk).strip()
                if chunk_text:
                    chunks.append({
                        "file_path": file_path,
                        "section": section_name,
                        "content": chunk_text,
                        "formatted_text": f"File: {file_path} | Section: {section_name}\n\n{chunk_text}"
                    })
                current_chunk = []
                current_size = 0
            
            header_text = line.lstrip("#").strip()
            section_name = header_text if header_text else "Overview"

        current_chunk.append(line)
        current_size += len(line)

        if current_size >= max_chunk_size:
            chunk_text = "\n".join(current_chunk).strip()
            if chunk_text:
                chunks.append({
                    "file_path": file_path,
                    "section": section_name,
                    "content": chunk_text,
                    "formatted_text": f"File: {file_path} | Section: {section_name}\n\n{chunk_text}"
                })
            current_chunk = []
            current_size = 0

    if current_chunk:
        chunk_text = "\n".join(current_chunk).strip()
        if chunk_text:
            chunks.append({
                "file_path": file_path,
                "section": section_name,
                "content": chunk_text,
                "formatted_text": f"File: {file_path} | Section: {section_name}\n\n{chunk_text}"
            })

    return chunks


class QdrantVectorBuilder:

    # BAAI/bge-base-en-v1.5: free, local, MIT-licensed, standard BERT architecture
    # (no trust_remote_code needed, so no risk of custom model code breaking against
    # newer transformers versions - a jina-embeddings-v2-base-code alternative was
    # tried first and hit exactly that failure). 768-dim, matches this class's
    # default vector_size.
    EMBEDDING_MODEL_NAME = "BAAI/bge-base-en-v1.5"

    # BGE's documented best practice: prepend this instruction to QUERIES only
    # (never to documents/chunks being indexed) for noticeably better retrieval.
    QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "

    def __init__(self, default_collection_name: str = "codebase_chunks", vector_size: int = 768):
        """One QdrantVectorBuilder now serves ANY number of collections through a single
        shared client + embedding model - collection_name is passed per-call instead of
        fixed at construction. This is what lets one process safely serve many chat
        sessions, each with its own collection (e.g. "session_<id>"), without opening
        multiple QdrantClients on the same storage path (which local-mode Qdrant does
        not allow - see the lock conflict this project hit earlier).

        default_collection_name is only used when a method is called without an
        explicit collection_name (kept for backward compatibility / simple scripts).
        """
        self.storage_path = os.getenv("QDRANT_STORAGE_PATH", "./data/qdrant_db")
        self.default_collection_name = default_collection_name
        self.vector_size = vector_size
        self.client = QdrantClient(path=self.storage_path)

        # First run downloads ~440MB of model weights from Hugging Face and caches
        # them locally (default cache dir: ~/.cache/huggingface). Every run after
        # that loads instantly from the local cache - no network call needed.
        print(f"📥 Loading local embedding model '{self.EMBEDDING_MODEL_NAME}' (first run downloads it)...")
        self.embedding_model = SentenceTransformer(self.EMBEDDING_MODEL_NAME)
        print("✅ Embedding model ready.")

    def close(self):
        """Closes the Qdrant client to release storage locks."""
        if hasattr(self, "client") and self.client is not None:
            self.client.close()

    def clear_collection(self, collection_name: str = None):
        """Deletes a specific collection (if it exists) and recreates it empty.
        Only affects the named collection - other sessions' collections are untouched."""
        collection_name = collection_name or self.default_collection_name
        collections = [c.name for c in self.client.get_collections().collections]
        if collection_name in collections:
            self.client.delete_collection(collection_name)
            print(f"🧹 Qdrant collection '{collection_name}' successfully cleared.")
        self._ensure_collection(collection_name)

    def delete_collection_if_exists(self, collection_name: str):
        """Permanently removes a session's collection (used when a chat is deleted).
        Unlike clear_collection(), this does NOT recreate an empty collection afterward."""
        collections = [c.name for c in self.client.get_collections().collections]
        if collection_name in collections:
            self.client.delete_collection(collection_name)
            print(f"🗑️ Qdrant collection '{collection_name}' deleted.")

    def _ensure_collection(self, collection_name: str):
        """Creates the given collection if it does not already exist."""
        if not self.client.collection_exists(collection_name=collection_name):
            self.client.create_collection(
                collection_name=collection_name,
                vectors_config=VectorParams(
                    size=self.vector_size,
                    distance=Distance.COSINE,
                ),
            )

    def _embed_texts(self, texts: List[str], batch_size: int = 16) -> List[List[float]]:
        """Batch-embeds a list of DOCUMENT strings locally. No network calls, no rate
        limits, no quota - just local compute. No instruction prefix (BGE only wants
        the query-side instruction, never on the document/passage side)."""
        clean_texts = [str(t).replace("\x00", "").strip() if t else "empty_chunk" for t in texts]
        embeddings = self.embedding_model.encode(
            clean_texts,
            batch_size=batch_size,
            show_progress_bar=len(clean_texts) > 20,
            convert_to_numpy=True,
        )
        return embeddings.tolist()

    def _embed_query(self, query_text: str) -> List[float]:
        """Embeds a single QUERY string, with BGE's recommended retrieval instruction
        prefix for better matching against document embeddings."""
        prefixed = f"{self.QUERY_INSTRUCTION}{query_text}"
        return self._embed_texts([prefixed])[0]

    def ingest_repo_data(self, repo_data: Any, collection_name: str = None):
        """Extracts multi-language AST code chunks & markdown doc chunks and upserts
        them into the given collection (defaults to self.default_collection_name)."""
        collection_name = collection_name or self.default_collection_name
        self._ensure_collection(collection_name)

        chunks = []
        payloads = []
        point_ids = []

        file_list = repo_data.get("files", []) if isinstance(repo_data, dict) else (repo_data if isinstance(repo_data, list) else [])

        for file_info in file_list:
            if not isinstance(file_info, dict):
                continue

            file_path = file_info.get("file_path", "")
            language = file_info.get("language", "")

            # 1. Process Markdown Documentation Files
            if language == "markdown" and "content" in file_info:
                md_chunks = chunk_markdown(file_info["content"], file_path)
                for idx, md_chunk in enumerate(md_chunks):
                    chunk_text = md_chunk["formatted_text"]
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_path}:doc:{md_chunk['section']}:{idx}"))

                    chunks.append(chunk_text)
                    point_ids.append(point_id)
                    payloads.append({
                        "file_path": file_path,
                        "type": "documentation",
                        "name": md_chunk["section"],
                        "section": md_chunk["section"],
                        "content": md_chunk["content"],
                    })

            # 2. Process Code Files with AST Chunks
            elif file_info.get("chunks"):
                for chunk in file_info["chunks"]:
                    entity_type = chunk.get("type", "code")
                    entity_name = chunk.get("name", "anonymous")
                    code_body = chunk.get("code", "")
                    
                    chunk_text = f"File: {file_path}\nType: {entity_type}\nName: {entity_name}\nCode:\n{code_body}"
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_path}:{entity_type}:{entity_name}:{chunk.get('start_line', 0)}"))

                    chunks.append(chunk_text)
                    point_ids.append(point_id)
                    payloads.append({
                        "file_path": file_path,
                        "type": entity_type,
                        "name": entity_name,
                        "start_line": chunk.get("start_line"),
                        "end_line": chunk.get("end_line"),
                        "content": code_body or chunk_text,
                    })

            # 3. Fallback for Raw Content or Function Lists
            elif "content" in file_info and file_info["content"]:
                chunk_text = f"File: {file_path}\nContent:\n{file_info['content']}"
                point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_path}:raw"))

                chunks.append(chunk_text)
                point_ids.append(point_id)
                payloads.append({
                    "file_path": file_path,
                    "type": "file_content",
                    "name": file_path,
                    "content": file_info["content"],
                })

            else:
                for func_name in file_info.get("functions", []):
                    chunk_text = f"Function '{func_name}' in file '{file_path}'"
                    point_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"{file_path}:{func_name}"))

                    chunks.append(chunk_text)
                    point_ids.append(point_id)
                    payloads.append({
                        "file_path": file_path,
                        "type": "function",
                        "name": func_name,
                        "content": chunk_text,
                    })

        if not chunks:
            print("⚠️ No valid chunks found for Qdrant vector ingestion.")
            return

        print(f"⚡ Embedding {len(chunks)} text/code chunks locally ({self.EMBEDDING_MODEL_NAME})...")

        embeddings = self._embed_texts(chunks)

        points = [
            PointStruct(id=pid, vector=emb, payload=pay)
            for pid, emb, pay in zip(point_ids, embeddings, payloads)
        ]

        self.client.upsert(
            collection_name=collection_name, points=points
        )

        print(f"✅ Qdrant vector ingestion complete for collection '{collection_name}'!")

    def search_similar(self, query_text: str, collection_name: str = None, limit: int = 5) -> list[dict]:
        """Searches for top-k similar chunks within the given collection (defaults to
        self.default_collection_name). Returns empty results gracefully if the
        collection doesn't exist yet (e.g. a chat that's never had a repo ingested)."""
        collection_name = collection_name or self.default_collection_name
        if not self.client.collection_exists(collection_name=collection_name):
            return []

        query_vector = self._embed_query(str(query_text))

        search_results = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            limit=limit,
        ).points

        return [
            {
                "score": hit.score,
                "file_path": hit.payload.get("file_path"),
                "name": hit.payload.get("name"),
                "type": hit.payload.get("type"),
                "content": hit.payload.get("content"),
            }
            for hit in search_results
        ]