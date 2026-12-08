import os
import json
import shutil
import tempfile
import traceback
import zipfile
from typing import Optional
from fastapi import FastAPI, HTTPException, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from git import Repo

# Internal Modules
from src.parser.repo_scanner import scan_repository
from src.vector.qdrant_builder import QdrantVectorBuilder, session_collection_name
from src.graph.neo4j_builder import Neo4jGraphBuilder
from src.agent.gitrag_pipeline import gitrag_pipeline, run_intent_and_retrieval, stream_synthesis

app = FastAPI(title="GitRAG Pilot API Core (Multi-Language AST + Qdrant + Neo4j)")

# CORS Setup
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Single shared Qdrant client + embedding model, and single shared Neo4j driver -
# reused across EVERY chat session. This is safe: qdrant_builder.py gives each
# session its own Qdrant COLLECTION, and neo4j_builder.py tags every node with a
# session_id property and filters by it in every query, so one shared instance can
# serve any number of isolated chat sessions without their data ever mixing.
qdrant_builder = QdrantVectorBuilder()
neo4j_builder = Neo4jGraphBuilder()


class IngestRequest(BaseModel):
    session_id: str
    repo_url: Optional[str] = None
    repoUrl: Optional[str] = None  # Supports camelCase from frontend


class ChatRequest(BaseModel):
    session_id: str
    message: str


@app.get("/")
def health_check():
    return {
        "status": "online",
        "system": "GitRAG Pilot API",
        "supported_languages": [".py", ".js", ".ts", ".java", ".c", ".cpp", ".rs", ".html", ".css", ".md", ".mdx"],
        "databases": ["Qdrant", "Neo4j"]
    }


def process_repository_pipeline(repo_dir: str, session_id: str):
    """Parses multi-language repository and ingests into Qdrant & Neo4j, scoped
    entirely to this chat's session_id. Re-ingesting only clears and replaces THIS
    session's data - every other session's linked repo is completely untouched."""
    print(f"🔍 Scanning AST across supported multi-language source files (session '{session_id}')...")
    repo_data = scan_repository(repo_dir)

    collection_name = session_collection_name(session_id)

    print(f"🧹 Clearing previous data for session '{session_id}'...")
    qdrant_builder.clear_collection(collection_name)
    neo4j_builder.clear_database(session_id)

    print("⚡ Ingesting multi-language vectors into Qdrant...")
    qdrant_builder.ingest_repo_data(repo_data, collection_name=collection_name)

    print("🌐 Ingesting multi-language structural graphs into Neo4j...")
    neo4j_builder.ingest_repo_data(repo_data, session_id=session_id)

    print(f"✅ Ingestion complete for session '{session_id}'.")


# -------------------------------------------------------------
# INGESTION ENDPOINTS (URL + ZIP) - SYNCHRONOUS / AWAITED
# -------------------------------------------------------------
@app.post("/api/ingest")
async def ingest_repo(request: IngestRequest):
    repo_url = request.repo_url or request.repoUrl

    if not repo_url:
        raise HTTPException(status_code=400, detail="Missing repository URL.")
    if not request.session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    temp_dir = tempfile.mkdtemp()
    try:
        print(f"📦 Cloning repo: {repo_url}")
        Repo.clone_from(repo_url, temp_dir)
        
        # Runs the pipeline synchronously so the request blocks until fully ingested
        process_repository_pipeline(temp_dir, request.session_id)
        return {"status": "success", "message": f"Successfully ingested {repo_url}"}
    except Exception as e:
        print(f"❌ Ingestion failed: {e}")
        traceback.print_exc()  # full traceback in the server console for real debugging
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


@app.post("/api/ingest/zip")
async def ingest_zip(file: UploadFile = File(...), session_id: str = Form(...)):
    if not file.filename.endswith('.zip'):
        raise HTTPException(status_code=400, detail="Only .zip files are supported.")
    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    temp_dir = tempfile.mkdtemp()
    try:
        zip_path = os.path.join(temp_dir, file.filename)
        with open(zip_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)

        extract_dir = os.path.join(temp_dir, "extracted")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(extract_dir)

        # Runs the pipeline synchronously so the request blocks until fully ingested
        process_repository_pipeline(extract_dir, session_id)
        return {"status": "success", "message": f"Successfully ingested {file.filename}"}
    except Exception as e:
        print(f"❌ Zip ingestion failed: {e}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Zip ingestion failed: {str(e)}")
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# -------------------------------------------------------------
# AGENT CHAT STREAMING ENDPOINT (LANGGRAPH AGENT)
# -------------------------------------------------------------
@app.post("/api/chat")
async def chat_stream(request: ChatRequest):
    user_query = request.message
    session_id = request.session_id

    if not session_id:
        raise HTTPException(status_code=400, detail="Missing session_id.")

    try:
        # Fast, blocking part: intent classification + hybrid retrieval, scoped to
        # this chat's session_id so retrieval only ever sees this chat's linked repo.
        # Reuse the already-open global qdrant_builder/neo4j_builder instances
        # instead of letting retrieval_node() open new ones - local-mode Qdrant
        # can only have one open client per storage folder at a time, so a second
        # instance here would silently fail to connect and return empty results.
        state = run_intent_and_retrieval(user_query, session_id=session_id, qdrant_builder=qdrant_builder, neo4j_builder=neo4j_builder)
        code_hits = state.get("retrieved_code", [])
        impact_report = state.get("impact_report")

        # Format citations for frontend
        citations = [
            {
                "source": hit.get("file_path", "Unknown file"),
                "content": hit.get("content", "")[:150] + "..." if len(hit.get("content", "")) > 150 else hit.get("content", ""),
            }
            for hit in code_hits
        ]

        def generate_response():
            if citations:
                yield f"__CITATIONS__:{json.dumps(citations)}\n\n"
            if impact_report:
                # Raw structured impact data (not just the LLM's paraphrase of it) so
                # the frontend can render an actual dependency diagram from real
                # graph data, not from text the LLM generated.
                yield f"__IMPACT__:{json.dumps(impact_report)}\n\n"
            # Real token-by-token streaming from Groq, instead of blocking until the
            # whole response is ready and yielding it as a single chunk.
            for token in stream_synthesis(state):
                yield token

        return StreamingResponse(generate_response(), media_type="text/event-stream")

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


# -------------------------------------------------------------
# PER-SESSION DELETE ENDPOINT
# -------------------------------------------------------------
# Replaces the old global DELETE /api/index/clear, which used to wipe EVERY
# session's data at once - that made no sense once multiple chats each have their
# own linked repo. Deleting a chat now only removes that one chat's data.
@app.delete("/api/sessions/{session_id}")
async def delete_session(session_id: str):
    """Permanently deletes one chat session's linked repo data: its Qdrant
    collection and its session_id-tagged Neo4j nodes. Other sessions are
    completely unaffected."""
    try:
        qdrant_builder.delete_collection_if_exists(session_collection_name(session_id))
        neo4j_builder.clear_database(session_id)
        return {"status": "success", "message": f"Deleted data for session '{session_id}'."}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to delete session data: {str(e)}")


# -------------------------------------------------------------
# INTERACTIVE CODEBASE MAP ENDPOINTS (Tier 3)
# -------------------------------------------------------------
# Three-level expand-on-click design: overview (files) -> entities in one file
# -> callers/callees of one entity. Never dumps the whole graph at once - that
# doesn't scale past a toy repo and would be unusable in the UI regardless.
@app.get("/api/graph/{session_id}/overview")
async def graph_overview(session_id: str):
    """Top-level view: one row per file with its entity count. This is what
    renders first when the interactive map opens."""
    try:
        files = neo4j_builder.get_file_overview(session_id)
        return {"files": files}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch graph overview: {str(e)}")


@app.get("/api/graph/{session_id}/files/{file_path:path}/entities")
async def graph_file_entities(session_id: str, file_path: str):
    """Second level: entities (functions/classes/constants) inside one specific
    file, fetched only when that file's node is clicked/expanded."""
    try:
        entities = neo4j_builder.get_entities_in_file(file_path, session_id)
        return {"file_path": file_path, "entities": entities}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch file entities: {str(e)}")


@app.get("/api/graph/{session_id}/entities/{entity_id:path}/neighbors")
async def graph_entity_neighbors(session_id: str, entity_id: str):
    """Third level: direct callers and callees of one specific entity (identified
    by its exact internal id, "file_path::name"), fetched only when that entity's
    node is clicked/expanded."""
    try:
        result = neo4j_builder.get_node_neighbors(entity_id, session_id)
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to fetch entity neighbors: {str(e)}")