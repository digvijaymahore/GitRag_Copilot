import os
import time
from typing import List, Dict, Any
from neo4j import GraphDatabase, exceptions
from dotenv import load_dotenv

load_dotenv()


class Neo4jGraphBuilder:
    def __init__(self):
        # Reads configuration from backend/.env
        self.uri = os.getenv("NEO4J_URI", "neo4j+ssc://1a3c9a79.databases.neo4j.io:7687")
        self.user = os.getenv("NEO4J_USER", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD", "")

        # Cloud-optimized driver configuration for Neo4j Aura
        self.driver = GraphDatabase.driver(
            self.uri,
            auth=(self.user, self.password),
            max_connection_lifetime=30,          # Recycles idle connections every 30s
            max_connection_pool_size=50,         # Allows pool size for parallel operations
            connection_acquisition_timeout=60.0, # Waits up to 60s for a free connection
            keep_alive=True                       # Sends keep-alive packets to avoid Aura timeouts
        )
        self._ensure_schema()

    def _execute_query(self, query: str, parameters: Dict[str, Any] = None, max_retries: int = 3):
        """Helper to run Neo4j queries with exponential backoff on connection drops."""
        parameters = parameters or {}
        for attempt in range(max_retries):
            try:
                with self.driver.session() as session:
                    return session.run(query, parameters).data()
            except (exceptions.ServiceUnavailable, exceptions.SessionExpired, exceptions.DriverError) as e:
                print(f"⚠️ Neo4j connection hiccup (Attempt {attempt + 1}/{max_retries}): {e}")
                if attempt == max_retries - 1:
                    raise e
                time.sleep(1.5 * (attempt + 1))  # Exponential delay before retry

    def _ensure_schema(self):
        """Ensures labels, properties, and relationship types exist in Neo4j schema to
        suppress DBMS warnings, and enforces per-session isolation.

        IMPORTANT: this DROPS the old global uniqueness constraints on File.path and
        CodeEntity.id. Those constraints assumed one File/CodeEntity was ever uniquely
        identified by its path/id ACROSS THE WHOLE DATABASE - which was fine when there
        was only ever one global repo, but actively corrupts data now that many chat
        sessions share this one Neo4j database: two sessions both ingesting a file
        called "models.py" would get merged into the SAME node under the old scheme.
        Isolation is now enforced by adding a session_id property to every MERGE match
        pattern instead (two nodes with the same path/id but different session_id are
        treated as different nodes), backed by a composite index for query performance.
        """
        schema_queries = [
            "DROP CONSTRAINT file_path IF EXISTS",
            "DROP CONSTRAINT code_entity_id IF EXISTS",
            "CREATE INDEX file_session_idx IF NOT EXISTS FOR (f:File) ON (f.session_id, f.path)",
            "CREATE INDEX entity_session_idx IF NOT EXISTS FOR (e:CodeEntity) ON (e.session_id, e.id)",
            "CREATE INDEX doc_summary_idx IF NOT EXISTS FOR (f:File) ON (f.path)",
            # Warm-up queries to initialize optional labels, relationships, and property keys
            "MERGE (d:Documentation {temp: true}) SET d.summary = coalesce(d.summary, '') REMOVE d.temp",
            "MERGE (e1:CodeEntity {id: '__warmup_1__', session_id: '__warmup__'}) MERGE (e2:CodeEntity {id: '__warmup_2__', session_id: '__warmup__'}) MERGE (e1)-[:CALLS]->(e2) DETACH DELETE e1, e2"
        ]
        for query in schema_queries:
            try:
                self._execute_query(query)
            except Exception:
                pass

    def clear_database(self, session_id: str):
        """Deletes only the nodes/relationships tagged with this session_id - other
        sessions' data in the same shared database is untouched."""
        query = "MATCH (n {session_id: $session_id}) DETACH DELETE n"
        try:
            self._execute_query(query, {"session_id": session_id})
            print(f"🧹 Neo4j graph cleared for session '{session_id}'.")
        except Exception as e:
            print(f"⚠️ Error while clearing Neo4j session data: {e}")

    def ingest_repo_data(self, repo_data, session_id: str):
        """Ingests file nodes, markdown docs, function/class declarations, and call
        graphs, tagging every node with session_id so this session's data stays
        isolated from every other session sharing this same Neo4j database.

        Accepts either the raw dict scan_repository() returns
        ({"files": [...], "total_functions": N, "total_classes": M}) or a bare list
        of file entries directly. THIS MATTERS: without unwrapping the dict here,
        `for item in repo_data` silently iterates over the dict's 3 KEYS
        ("files"/"total_functions"/"total_classes") instead of any real file data -
        every isinstance(item, dict) check then fails, so file_batch/entity_batch/
        call_batch all stay empty and NOTHING gets written to Neo4j, without any
        error ever being raised. qdrant_builder.py already guards against this
        exact same shape mismatch; this mirrors that same defensive unwrapping.
        """
        file_list = repo_data.get("files", []) if isinstance(repo_data, dict) else (repo_data if isinstance(repo_data, list) else [])

        if not file_list:
            print("⚠️ No data provided for Neo4j graph ingestion.")
            return

        print(f"🌐 Ingesting {len(file_list)} file entities into Neo4j for session '{session_id}'...")

        # 1. Create File & Documentation Nodes with defensive fallback summary extraction
        file_query = """
        UNWIND $batch AS item
        MERGE (f:File {path: item.file_path, session_id: item.session_id})
        SET f.language = item.language, f.is_test = item.is_test
        WITH f, item
        WHERE item.language = 'markdown'
        SET f:Documentation, f.summary = item.summary
        """
        file_batch = []
        for item in file_list:
            if isinstance(item, dict) and "file_path" in item:
                summary = ""
                if item.get("language") == "markdown":
                    # Extract from entity summary if available
                    if item.get("entities") and isinstance(item["entities"], list) and len(item["entities"]) > 0:
                        summary = item["entities"][0].get("summary", "")
                    
                    # Direct raw markdown text fallback snippet
                    if not summary and "content" in item:
                        summary = item["content"][:1500]

                file_batch.append({
                    "file_path": item["file_path"],
                    "language": item.get("language", "unknown"),
                    "summary": summary,
                    "is_test": bool(item.get("is_test", False)),
                    "session_id": session_id
                })

        if file_batch:
            self._execute_query(file_query, {"batch": file_batch})

        # 2. Create Code Entity Nodes (Functions, Classes, Structs) & CONTAINS Relationships
        entity_query = """
        UNWIND $batch AS item
        MATCH (f:File {path: item.file_path, session_id: item.session_id})
        MERGE (e:CodeEntity {id: item.entity_id, session_id: item.session_id})
        SET e.name = item.name,
            e.type = item.type,
            e.start_line = item.start_line,
            e.end_line = item.end_line
        MERGE (f)-[:CONTAINS]->(e)
        """
        entity_batch = []
        for file_item in file_list:
            if not isinstance(file_item, dict):
                continue
            file_path = file_item.get("file_path", "")
            
            # Skip code entities for markdown files
            if file_item.get("language") == "markdown":
                continue

            for entity in file_item.get("entities", []):
                if isinstance(entity, dict):
                    name = entity.get("name", "unknown")
                    e_type = entity.get("type", "function")
                    start_line = entity.get("start_line", 0)
                    end_line = entity.get("end_line", 0)
                elif isinstance(entity, str):
                    name = entity
                    e_type = "function"
                    start_line = 0
                    end_line = 0
                else:
                    continue

                entity_id = f"{file_path}::{name}"
                entity_batch.append({
                    "file_path": file_path,
                    "entity_id": entity_id,
                    "name": name,
                    "type": e_type,
                    "start_line": start_line,
                    "end_line": end_line,
                    "session_id": session_id
                })

        if entity_batch:
            self._execute_query(entity_query, {"batch": entity_batch})

        # 3. Create Function Calls / Dependencies (CALLS Relationships)
        # Both source AND target are scoped to session_id - without this, two
        # sessions with same-named functions (e.g. both defining "helper") would
        # incorrectly get linked to each other's CodeEntity nodes.
        call_query = """
        UNWIND $batch AS item
        MATCH (source:CodeEntity {id: item.source_id, session_id: item.session_id})
        MATCH (target:CodeEntity {name: item.target_name, session_id: item.session_id})
        MERGE (source)-[:CALLS]->(target)
        """
        call_batch = []
        for file_item in file_list:
            if not isinstance(file_item, dict) or file_item.get("language") == "markdown":
                continue
            file_path = file_item.get("file_path", "")
            
            for entity in file_item.get("entities", []):
                if isinstance(entity, dict):
                    source_name = entity.get("name")
                    calls = entity.get("calls", [])
                elif isinstance(entity, str):
                    source_name = entity
                    calls = []
                else:
                    continue

                if not source_name:
                    continue

                source_id = f"{file_path}::{source_name}"
                
                for called_func in calls:
                    target_name = called_func.get("name") if isinstance(called_func, dict) else str(called_func)
                    if target_name:
                        call_batch.append({
                            "source_id": source_id,
                            "target_name": target_name,
                            "session_id": session_id
                        })

        if call_batch:
            self._execute_query(call_query, {"batch": call_batch})

        print(f"✅ Neo4j graph ingestion complete for session '{session_id}'!")

    def get_function_dependencies(self, function_name: str, session_id: str) -> List[Dict[str, Any]]:
        """Queries function dependencies, callers, or doc summaries for context
        generation - scoped entirely to session_id so results never mix in another
        session's data."""
        query = """
        OPTIONAL MATCH (d:Documentation {session_id: $session_id})
        WITH [s IN collect(d.summary) WHERE s IS NOT NULL][..3] AS doc_summaries
        OPTIONAL MATCH (e:CodeEntity {session_id: $session_id})
        WHERE $func_name <> '' AND toLower(e.name) CONTAINS toLower($func_name)
        OPTIONAL MATCH (e)-[:CALLS]->(target:CodeEntity {session_id: $session_id})
        OPTIONAL MATCH (caller:CodeEntity {session_id: $session_id})-[:CALLS]->(e)
        RETURN e.name AS entity, 
               [t IN collect(DISTINCT target.name) WHERE t IS NOT NULL] AS calls, 
               [c IN collect(DISTINCT caller.name) WHERE c IS NOT NULL] AS called_by,
               doc_summaries
        LIMIT 10
        """
        try:
            return self._execute_query(query, {"func_name": function_name or "", "session_id": session_id})
        except Exception as e:
            print(f"⚠️ Error querying graph dependencies: {e}")
            return []

    def get_impact_analysis(self, entity_name: str, session_id: str, max_depth: int = 3) -> Dict[str, Any]:
        """The core "change impact analysis" engine. Answers TWO genuinely different
        questions in one call, since real usage conflates them ("what breaks if I
        change X" vs "what does X call" look similar but are opposite directions):

        1. BACKWARDS (multi-hop): who calls this entity, who calls those callers,
           etc, up to max_depth hops - "what would be affected if this changes".
        2. FORWARDS (one-hop only): what does this entity itself call - "what are
           this entity's own dependencies". Deliberately only one hop deep, since
           "what does X call" is asking about X's own body, not a transitive
           blast-radius question the way the backwards direction is.

        This is the ONE traversal that multi-hop impact analysis, test-impact
        analysis, and the impact score are all built on top of - they each just
        interpret this same result differently, rather than each re-querying Neo4j
        with their own duplicate logic.

        Returns:
            {
                "target_name": str,      # the resolved entity name actually matched
                "found": bool,           # False only if entity_name matched nothing at all
                "direct": [...],         # hop_distance == 1 (directly calls this entity)
                "indirect": [...],       # hop_distance > 1 (transitively depends on it)
                "calls_made": [...],     # what THIS entity itself calls (one hop forward)
                "affected_tests": [...], # subset of direct+indirect where the file is a test
                "max_depth_reached": int,
            }
            Each entry in direct/indirect/calls_made is {"name", "file_path", ...}.
        """
        # Cypher's variable-length relationship bound (*1..N) must be a literal
        # integer baked into the query text - it cannot be passed as a bound
        # parameter. Clamping here (rather than trusting the caller) keeps this
        # safe even though max_depth is an internal value, not raw user input.
        max_depth = max(1, min(int(max_depth), 6))

        def _run(match_clause: str) -> List[Dict[str, Any]]:
            query = f"""
            MATCH (target:CodeEntity {{session_id: $session_id}})
            WHERE {match_clause}
            WITH target
            LIMIT 1
            OPTIONAL MATCH path = (caller:CodeEntity {{session_id: $session_id}})-[:CALLS*1..{max_depth}]->(target)
            WITH target, caller, min(length(path)) AS hop_distance
            OPTIONAL MATCH (f:File {{session_id: $session_id}})-[:CONTAINS]->(caller)
            RETURN target.name AS target_name,
                   caller.name AS caller_name,
                   f.path AS caller_file,
                   coalesce(f.is_test, false) AS is_test,
                   hop_distance
            ORDER BY hop_distance ASC
            """
            return self._execute_query(query, {"session_id": session_id, "entity_name": entity_name})

        def _run_callees(resolved_name: str) -> List[Dict[str, Any]]:
            query = """
            MATCH (target:CodeEntity {session_id: $session_id, name: $resolved_name})
            OPTIONAL MATCH (target)-[:CALLS]->(callee:CodeEntity {session_id: $session_id})
            OPTIONAL MATCH (f:File {session_id: $session_id})-[:CONTAINS]->(callee)
            RETURN callee.name AS callee_name, f.path AS callee_file
            """
            return self._execute_query(query, {"session_id": session_id, "resolved_name": resolved_name})

        empty_result = {
            "target_name": entity_name, "found": False,
            "direct": [], "indirect": [], "calls_made": [], "affected_tests": [], "max_depth_reached": 0,
        }

        try:
            # Exact match first (avoids ambiguity for a "what breaks if I change X"
            # analysis); fall back to substring match only if nothing matched exactly.
            rows = _run("toLower(target.name) = toLower($entity_name)")
            if not rows:
                rows = _run("toLower(target.name) CONTAINS toLower($entity_name)")
        except Exception as e:
            print(f"⚠️ Error running impact analysis: {e}")
            return empty_result

        if not rows:
            return empty_result

        resolved_name = rows[0]["target_name"]
        direct, indirect, affected_tests = [], [], []
        max_hop_seen = 0

        for row in rows:
            if row.get("caller_name") is None:
                continue  # target was found, but nothing calls it - nothing to report
            entry = {
                "name": row["caller_name"],
                "file_path": row["caller_file"],
                "is_test": bool(row["is_test"]),
                "hop_distance": row["hop_distance"],
            }
            max_hop_seen = max(max_hop_seen, row["hop_distance"])
            (direct if row["hop_distance"] == 1 else indirect).append(entry)
            if entry["is_test"]:
                affected_tests.append({"name": entry["name"], "file_path": entry["file_path"]})

        calls_made = []
        try:
            callee_rows = _run_callees(resolved_name)
            for row in callee_rows:
                if row.get("callee_name") is not None:
                    calls_made.append({"name": row["callee_name"], "file_path": row["callee_file"]})
        except Exception as e:
            print(f"⚠️ Error fetching callees for {resolved_name!r}: {e}")

        return {
            "target_name": resolved_name,
            "found": True,
            "direct": direct,
            "indirect": indirect,
            "calls_made": calls_made,
            "affected_tests": affected_tests,
            "max_depth_reached": max_hop_seen,
        }

    def get_file_overview(self, session_id: str) -> List[Dict[str, Any]]:
        """Top-level view for the interactive codebase map: one row per file, with
        how many CodeEntity nodes it contains. This is the FIRST thing rendered -
        deliberately small and cheap, since dumping every function/class up front
        for a large repo would be both slow and visually unusable. Functions/
        classes are only fetched on-demand when a file node is clicked
        (see get_entities_in_file)."""
        query = """
        MATCH (f:File {session_id: $session_id})
        OPTIONAL MATCH (f)-[:CONTAINS]->(e:CodeEntity)
        RETURN f.path AS file_path, f.language AS language,
               coalesce(f.is_test, false) AS is_test,
               count(e) AS entity_count
        ORDER BY f.path
        """
        try:
            return self._execute_query(query, {"session_id": session_id})
        except Exception as e:
            print(f"⚠️ Error fetching file overview: {e}")
            return []

    def get_entities_in_file(self, file_path: str, session_id: str) -> List[Dict[str, Any]]:
        """Second level of the interactive map: entities (functions/classes/
        constants) contained in one specific file, fetched only when that file's
        node is clicked/expanded in the UI."""
        query = """
        MATCH (f:File {path: $file_path, session_id: $session_id})-[:CONTAINS]->(e:CodeEntity)
        RETURN e.id AS entity_id, e.name AS name, e.type AS type,
               e.start_line AS start_line, e.end_line AS end_line
        ORDER BY e.start_line
        """
        try:
            return self._execute_query(query, {"file_path": file_path, "session_id": session_id})
        except Exception as e:
            print(f"⚠️ Error fetching entities for file {file_path!r}: {e}")
            return []

    def get_node_neighbors(self, entity_id: str, session_id: str) -> Dict[str, Any]:
        """Third level of the interactive map: for one specific entity (identified
        by its exact internal id, "file_path::name" - not just its name, to avoid
        ambiguity between same-named functions in different files), return its
        direct callers and callees for expand-on-click exploration.
        """
        query = """
        MATCH (e:CodeEntity {id: $entity_id, session_id: $session_id})
        OPTIONAL MATCH (caller:CodeEntity {session_id: $session_id})-[:CALLS]->(e)
        OPTIONAL MATCH (f1:File {session_id: $session_id})-[:CONTAINS]->(caller)
        WITH e, collect(DISTINCT {id: caller.id, name: caller.name, file_path: f1.path}) AS callers
        OPTIONAL MATCH (e)-[:CALLS]->(callee:CodeEntity {session_id: $session_id})
        OPTIONAL MATCH (f2:File {session_id: $session_id})-[:CONTAINS]->(callee)
        RETURN e.id AS entity_id, e.name AS name, e.type AS type,
               callers,
               collect(DISTINCT {id: callee.id, name: callee.name, file_path: f2.path}) AS callees
        """
        try:
            rows = self._execute_query(query, {"entity_id": entity_id, "session_id": session_id})
            if not rows:
                return {"found": False, "entity_id": entity_id}
            row = rows[0]
            callers = [c for c in row.get("callers", []) if c.get("id") is not None]
            callees = [c for c in row.get("callees", []) if c.get("id") is not None]
            return {
                "found": True,
                "entity_id": row["entity_id"],
                "name": row["name"],
                "type": row["type"],
                "callers": callers,
                "callees": callees,
            }
        except Exception as e:
            print(f"⚠️ Error fetching neighbors for {entity_id!r}: {e}")
            return {"found": False, "entity_id": entity_id}

    def close(self):
        """Closes the driver connection pool."""
        if self.driver:
            self.driver.close()
            print("🔌 Neo4j driver connection closed.")