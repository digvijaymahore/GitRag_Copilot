import os
import json
import re
from typing import TypedDict, List, Dict, Any
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from langgraph.graph import StateGraph, START, END

from src.vector.qdrant_builder import QdrantVectorBuilder, session_collection_name
from src.graph.neo4j_builder import Neo4jGraphBuilder
from src.analysis.impact_score import build_impact_report

load_dotenv()


class GitRAGState(TypedDict):
    user_query: str
    intent: str  # "explain", "find_bugs", "fix_bug", or "impact_analysis"
    retrieved_code: List[Dict[str, Any]]
    retrieved_graph: List[Dict[str, Any]]
    final_response: str
    impact_report: Dict[str, Any]  # only populated when intent == "impact_analysis"


api_key = os.getenv("GROQ_API_KEY", "").strip().strip('"').strip("'")
MODEL_NAME = "openai/gpt-oss-120b"
MAX_GRAPH_LOOKUPS = 5  # cap on how many distinct entities from vector search trigger a graph lookup

llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0.0,
    max_tokens=100,
    groq_api_key=api_key
)

synthesis_llm = ChatGroq(
    model=MODEL_NAME,
    temperature=0.2,
    max_tokens=4096,
    groq_api_key=api_key
)


def intent_classifier_node(state: GitRAGState) -> GitRAGState:
    """Classifies user query into 'explain', 'find_bugs', 'fix_bug', or 'impact_analysis'."""
    query = state["user_query"]

    system_prompt = (
        "You are an intent classifier for a software engineering AI assistant.\n"
        "Analyze the user query and classify it into EXACTLY ONE of these categories:\n"
        "1. 'explain' - General questions, greetings, or understanding code/architecture.\n"
        "2. 'find_bugs' - Auditing, inspecting, or finding errors in code.\n"
        "3. 'fix_bug' - Writing corrected code, refactoring, or providing code solutions.\n"
        "4. 'impact_analysis' - Questions about who is AFFECTED BY changing a specific "
        "function/class (REVERSE direction - who depends ON it, who calls INTO it). "
        "Examples: 'what breaks if I change X', 'what calls X' (i.e. who calls INTO X), "
        "'what depends on Z', 'which tests cover X', 'what is the impact of modifying X'.\n"
        "   CRITICAL DIRECTIONALITY RULE: 'what does X call' or 'what functions does X "
        "use/call' asks the OPPOSITE direction (X's own outgoing calls, not who calls "
        "into X) - classify THOSE as 'explain', never as 'impact_analysis'. "
        "'what calls X' (reverse) and 'what does X call' (forward) are different questions.\n"
        "5. 'change_planning' - Questions asking how to ADD a new feature/capability that "
        "doesn't exist yet. Examples: 'how do I add Google OAuth', 'what files would I need "
        "to change to add email verification', 'I want to add a new endpoint for X'.\n\n"
        "Respond ONLY with one word: 'explain', 'find_bugs', 'fix_bug', 'impact_analysis', or 'change_planning'."
    )

    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=f"User query: '{query}'")
    ]

    try:
        response = llm.invoke(messages)
        predicted_intent = response.content.strip().lower()
    except Exception:
        predicted_intent = "explain"

    valid_intents = ["explain", "find_bugs", "fix_bug", "impact_analysis", "change_planning"]
    if predicted_intent not in valid_intents:
        predicted_intent = "explain"

    return {**state, "intent": predicted_intent}


_STOPWORDS_FOR_ENTITY_FALLBACK = {
    "what", "does", "do", "did", "is", "are", "was", "were", "the", "a", "an",
    "this", "that", "breaks", "break", "if", "i", "change", "changed", "changing",
    "calls", "call", "called", "calling", "function", "method", "class", "depends",
    "depend", "dependency", "dependencies", "on", "of", "in", "for", "to", "and",
    "or", "affect", "affects", "affected", "impact", "would", "will", "my",
    "modify", "modifying", "modifies",
}


def _regex_fallback_entity(query: str) -> str:
    """Very simple fallback for when the LLM extraction comes back empty (a real,
    observed quirk with certain phrasings - see extract_target_entity's logging).
    Picks the most identifier-looking token in the query (snake_case or
    camelCase), skipping common English words from the question itself.
    """
    tokens = re.findall(r"[A-Za-z_][A-Za-z0-9_]*", query)
    candidates = [t for t in tokens if t.lower() not in _STOPWORDS_FOR_ENTITY_FALLBACK]
    for t in candidates:
        looks_like_identifier = "_" in t or (not t.isupper() and any(c.isupper() for c in t[1:]))
        if looks_like_identifier:
            return t
    return candidates[-1] if candidates else ""


def extract_target_entity(query: str) -> str:
    """Uses a lightweight LLM call to pull out the specific function/class name the
    user is asking about, for impact-analysis-style questions ("what breaks if I
    change X" -> "X"). Falls back to a simple regex heuristic if the LLM call
    returns empty output - an observed real quirk for certain phrasings ("what
    does X call?"), not a coding error on our side, but still needs a safety net.
    """
    system_prompt = (
        "Extract ONLY the specific function, method, or class name the user is asking "
        "about. Respond with ONLY the exact identifier - no explanation, no punctuation, "
        "no quotes, no surrounding words. If no specific named entity is mentioned, "
        "respond with exactly: NONE"
    )
    messages = [SystemMessage(content=system_prompt), HumanMessage(content=query)]
    try:
        response = llm.invoke(messages)
        raw = response.content
        entity = raw.strip().strip('`"\'.,;: ')
        print(f"🔍 Entity extraction raw LLM response: {raw!r} -> cleaned: {entity!r}")
        if entity.upper() == "NONE":
            print(f"⚠️ Entity extraction: LLM said NONE for query: {query!r}")
            return ""
        if not entity:
            fallback = _regex_fallback_entity(query)
            print(f"⚠️ Entity extraction: LLM returned empty output, falling back to regex: {fallback!r}")
            return fallback
        return entity
    except Exception as e:
        print(f"⚠️ Entity extraction failed: {e}")
        fallback = _regex_fallback_entity(query)
        print(f"⚠️ Falling back to regex extraction: {fallback!r}")
        return fallback


def impact_analysis_node(state: GitRAGState, session_id: str = "default", neo4j_builder: "Neo4jGraphBuilder" = None, max_depth: int = 3) -> GitRAGState:
    """Runs the change-impact-analysis engine (Neo4jGraphBuilder.get_impact_analysis)
    for the entity named in the user's query, and stores the resulting report on
    state["impact_report"] for build_synthesis_messages() to explain faithfully.

    Only reuses/closes neo4j_builder following the same ownership pattern as
    retrieval_node() - reuse main.py's shared instance when given one, otherwise
    open and close a standalone one.
    """
    query = state["user_query"]
    entity_name = extract_target_entity(query)
    print(f"🔍 Impact analysis: extracted entity_name={entity_name!r} for session_id={session_id!r}")

    owns_neo4j = neo4j_builder is None
    neo4j = neo4j_builder if neo4j_builder is not None else Neo4jGraphBuilder()
    try:
        if entity_name:
            raw_result = neo4j.get_impact_analysis(entity_name, session_id=session_id, max_depth=max_depth)
            print(f"🔍 Impact analysis: found={raw_result.get('found')} resolved_name={raw_result.get('target_name')!r}")
        else:
            raw_result = {"target_name": query, "found": False}
    except Exception as e:
        print(f"⚠️ Impact analysis note: {e}")
        raw_result = {"target_name": entity_name or query, "found": False}
    finally:
        if owns_neo4j:
            neo4j.close()

    report = build_impact_report(raw_result)
    return {**state, "impact_report": report}


def retrieval_node(state: GitRAGState, session_id: str = "default", qdrant_builder: "QdrantVectorBuilder" = None, neo4j_builder: "Neo4jGraphBuilder" = None) -> GitRAGState:
    """Retrieves context from Qdrant vector storage and Neo4j graph storage, scoped
    entirely to this chat's session_id - so different chats' repos never leak into
    each other even though they share one Qdrant client and one Neo4j database.

    Accepts optional pre-built qdrant_builder/neo4j_builder instances to reuse. This
    matters a lot for Qdrant specifically: local-mode Qdrant (QdrantClient(path=...))
    can only have ONE open client per storage folder at a time. main.py keeps a single
    global QdrantVectorBuilder open for the whole server's lifetime; if this function
    used to create its own fresh QdrantVectorBuilder() on every single /api/chat call,
    that second client failed to open (RuntimeError: storage folder already accessed
    by another instance), got silently swallowed by the except block below, and left
    retrieved_code permanently empty - which is why every chat answer fell back to
    "no context found" even after a successful ingest.

    Falls back to creating standalone instances when none are passed (e.g. when
    gitrag_pipeline.invoke() is used directly, as in test_pipeline.py) - those
    standalone instances ARE closed afterward since this function owns them.
    """
    query = state["user_query"]
    collection_name = session_collection_name(session_id)

    vector_results = []
    owns_qdrant = qdrant_builder is None
    qdrant = qdrant_builder if qdrant_builder is not None else QdrantVectorBuilder()
    try:
        vector_results = qdrant.search_similar(query_text=query, collection_name=collection_name, limit=5)

        # Force fetching README/overview documentation if missing from top semantic hits
        has_readme = any("readme" in res.get("file_path", "").lower() for res in vector_results)
        if not has_readme:
            readme_hits = qdrant.search_similar(
                query_text="README project overview documentation", collection_name=collection_name, limit=2
            )
            vector_results.extend(readme_hits)

        if owns_qdrant:
            qdrant.close()
    except Exception as e:
        print(f"⚠️ Vector retrieval note: {e}")

    # Query graph dependencies for the actual code entities the vector search surfaced,
    # rather than the raw natural-language query. The user's query text almost never
    # matches a real function/class name via the CONTAINS substring match in
    # get_function_dependencies(), so passing it directly left graph_results empty.
    entity_names = []
    for hit in vector_results:
        name = hit.get("name")
        hit_type = hit.get("type")
        if name and hit_type in ("function", "class") and name not in entity_names:
            entity_names.append(name)
    entity_names = entity_names[:MAX_GRAPH_LOOKUPS]

    graph_results = []
    owns_neo4j = neo4j_builder is None
    neo4j = neo4j_builder if neo4j_builder is not None else Neo4jGraphBuilder()
    try:
        for entity_name in entity_names:
            graph_results.extend(neo4j.get_function_dependencies(entity_name, session_id=session_id))
        if owns_neo4j:
            neo4j.close()
    except Exception as e:
        print(f"⚠️ Graph retrieval note: {e}")

    return {
        **state,
        "retrieved_code": vector_results,
        "retrieved_graph": graph_results,
    }


def format_context(code_snippets: List[Dict], graph_nodes: List[Dict]) -> str:
    """Formats multi-language vector snippets and Neo4j graph dependency data for the LLM.

    graph_nodes is whatever Neo4jGraphBuilder.get_function_dependencies() returns: a list of
    rows shaped like {"entity": str|None, "calls": [...], "called_by": [...], "doc_summaries": [...]}.
    (Not {"source", "relationship", "target"} - that shape is never produced anywhere in this codebase.)
    """
    if not code_snippets and not graph_nodes:
        return ""

    formatted = "### RETRIEVED REPOSITORY CONTEXT:\n"
    for item in code_snippets:
        file_path = item.get("file_path", "unknown")
        name = item.get("name", "unknown")
        type_ = item.get("type", "unknown")
        score = item.get("score", 0.0)
        code_body = item.get("content", "")

        formatted += f"\n--- File: `{file_path}` | Entity: `{name}` (Similarity: {score:.2f}) ---\n"
        if code_body:
            formatted += f"```\n{code_body}\n```\n"

    if graph_nodes:
        dependency_lines = []
        doc_summaries_seen = []

        for node in graph_nodes:
            entity = node.get("entity")
            calls = [c for c in (node.get("calls") or []) if c]
            called_by = [c for c in (node.get("called_by") or []) if c]

            if entity:
                if calls:
                    dependency_lines.append(f"- `{entity}` calls: {', '.join(calls)}")
                if called_by:
                    dependency_lines.append(f"- `{entity}` is called by: {', '.join(called_by)}")

            # doc_summaries is computed once per Cypher query and repeated on every
            # returned row, so dedupe before including it.
            for summary in (node.get("doc_summaries") or []):
                if summary and summary not in doc_summaries_seen:
                    doc_summaries_seen.append(summary)

        if dependency_lines:
            formatted += "\n### GRAPH DEPENDENCIES:\n" + "\n".join(dependency_lines) + "\n"

        if doc_summaries_seen:
            formatted += "\n### PROJECT DOCUMENTATION:\n"
            for summary in doc_summaries_seen:
                formatted += f"- {summary[:400].strip()}\n"

    return formatted


def build_impact_synthesis_messages(query: str, impact_report: Dict[str, Any]) -> List:
    """Builds the prompt for explaining an impact analysis report. This report is
    GROUND TRUTH computed directly from the repository's call graph, not a guess -
    the LLM's job here is strictly to explain it faithfully, never to add to it.
    Matches the hallucination-control principle: the LLM explains evidence, it is
    never the source of the evidence itself.
    """
    system_instruction = (
        "You are GitRAG Copilot's change-impact-analysis explainer.\n"
        "You are given a structured impact report computed directly from the repository's "
        "call graph. This data is GROUND TRUTH, not a guess - explain it clearly to the developer.\n"
        "The report contains TWO DIFFERENT DIRECTIONS of information - pay close attention to "
        "which one the user's question is actually asking about:\n"
        "- \"direct_impact\" / \"indirect_impact\" = WHO CALLS this entity (its callers) - answers "
        "'what breaks if I change X', 'what calls X', 'what depends on X'.\n"
        "- \"calls_made\" = WHAT THIS ENTITY ITSELF CALLS (its callees) - answers 'what does X call', "
        "'what does X depend on', 'what does X use internally'.\n"
        "These are OPPOSITE directions - do not mix them up or answer one when the user asked "
        "about the other.\n"
        "STRICT RULES:\n"
        "- Only mention files/functions that literally appear in the report below.\n"
        "- Never invent additional dependencies, callers, callees, or tests not listed here.\n"
        "- If \"found\" is false, say so plainly - do not guess at additional impact.\n"
        "- If the relevant list for what the user asked (callers vs callees) is empty, say so "
        "plainly rather than describing the other direction instead.\n"
        "- Mention the impact score and level, and briefly explain why, based on the counts given "
        "(the score is based on callers/impact, not on what the entity itself calls)."
    )
    user_prompt = f"Impact Report (JSON, ground truth from the code graph):\n{json.dumps(impact_report, indent=2)}\n\nUser Question: {query}"
    return [SystemMessage(content=system_instruction), HumanMessage(content=user_prompt)]


def build_change_planning_messages(query: str, context_str: str) -> List:
    """Builds the prompt for 'how do I add feature X' questions. Unlike impact
    analysis, this is inherently speculative - there's no existing graph edge to
    verify against for a feature that doesn't exist yet, so the retrieved existing
    code is only used as context for the project's conventions, not as proof.
    """
    system_instruction = (
        "You are GitRAG Copilot's change-planning assistant.\n"
        "The user wants to add a NEW feature or capability that does not yet exist in this "
        "repository. Using the retrieved existing code as context for the project's "
        "conventions and structure, suggest which existing files/functions would likely need "
        "to be modified, and what new files might need to be created.\n"
        "STRICT RULES:\n"
        "- Clearly label this as a SUGGESTION based on reasoning, NOT a fact verified against "
        "the codebase's actual dependency graph (unlike impact analysis, this cannot be confirmed).\n"
        "- Distinguish 'directly required changes' from 'components that may also need review'.\n"
        "- If the retrieved context doesn't give enough information to suggest specific files, "
        "say so honestly rather than inventing file names."
    )
    if context_str.strip():
        user_prompt = f"Existing Repository Context:\n{context_str}\n\nFeature Request: {query}"
    else:
        user_prompt = (
            f"Feature Request: {query}\n\n"
            "(No related existing code was found in this repository - base your answer on "
            "general software engineering practice, and say so explicitly.)"
        )
    return [SystemMessage(content=system_instruction), HumanMessage(content=user_prompt)]


def build_synthesis_messages(state: GitRAGState) -> List:
    """Builds the system/user messages for the synthesis LLM call.

    Shared by synthesis_node() (the blocking LangGraph node, used by gitrag_pipeline.invoke())
    and stream_synthesis() (real token-by-token streaming, used by /api/chat) so both paths
    always build the exact same prompt.
    """
    query = state["user_query"]
    intent = state.get("intent", "explain")

    # Impact-analysis questions are grounded entirely in the graph-computed report,
    # not in vector-retrieved code snippets - a different prompt path entirely.
    impact_report = state.get("impact_report")
    if impact_report:
        return build_impact_synthesis_messages(query, impact_report)

    code_snippets = state.get("retrieved_code", [])
    graph_nodes = state.get("retrieved_graph", [])

    context_str = format_context(code_snippets, graph_nodes)

    if intent == "change_planning":
        return build_change_planning_messages(query, context_str)

    if context_str.strip():
        # RAG Mode: Use retrieved codebase context without prompt-leakage keywords
        system_instruction = (
            "You are GitRAG Copilot, an expert software engineering assistant.\n"
            "Analyse the provided repository context to answer the user's query accurately.\n"
            "If the retrieved snippets do not contain enough relevant information to answer the question, state clearly what information is missing."
        )
        user_prompt = f"Repository Context:\n{context_str}\n\nUser Query: {query}"
    else:
        # Standalone Mode: Rely on pre-trained LLM knowledge for general requests
        system_instruction = (
            "You are GitRAG Copilot, an expert software engineering assistant.\n"
            "No custom repository context was found for this query, so answer directly using your general software development knowledge."
        )
        user_prompt = f"User Query: {query}"

    return [
        SystemMessage(content=system_instruction),
        HumanMessage(content=user_prompt)
    ]


def synthesis_node(state: GitRAGState) -> GitRAGState:
    messages = build_synthesis_messages(state)

    response = synthesis_llm.invoke(messages)

    return {**state, "final_response": response.content}


# Build LangGraph workflow
builder = StateGraph(GitRAGState)

builder.add_node("intent_classifier_node", intent_classifier_node)
builder.add_node("retrieval_node", retrieval_node)
builder.add_node("synthesis_node", synthesis_node)

builder.add_edge(START, "intent_classifier_node")
builder.add_edge("intent_classifier_node", "retrieval_node")
builder.add_edge("retrieval_node", "synthesis_node")
builder.add_edge("synthesis_node", END)

gitrag_pipeline = builder.compile()


def run_intent_and_retrieval(user_query: str, session_id: str = "default", qdrant_builder: "QdrantVectorBuilder" = None, neo4j_builder: "Neo4jGraphBuilder" = None) -> GitRAGState:
    """Runs the fast, non-streamed part of the pipeline: intent classification,
    then routes to EITHER the impact-analysis engine OR normal hybrid retrieval
    depending on what the classifier detected. Returns the resulting state, ready
    to hand to stream_synthesis().

    This exists so /api/chat can stream the (slow) synthesis step token-by-token
    while still reusing the exact same classification/retrieval logic as the
    blocking gitrag_pipeline.invoke() path.

    Pass main.py's already-open qdrant_builder/neo4j_builder through here so
    retrieval_node()/impact_analysis_node() reuse them instead of opening new ones
    (see retrieval_node's docstring for why that matters).
    """
    state: GitRAGState = {
        "user_query": user_query,
        "intent": "",
        "retrieved_code": [],
        "retrieved_graph": [],
        "final_response": "",
        "impact_report": {}
    }
    state = intent_classifier_node(state)

    if state["intent"] == "impact_analysis":
        state = impact_analysis_node(state, session_id=session_id, neo4j_builder=neo4j_builder)
    else:
        state = retrieval_node(state, session_id=session_id, qdrant_builder=qdrant_builder, neo4j_builder=neo4j_builder)

    return state


def stream_synthesis(state: GitRAGState):
    """Streams the synthesis LLM's response token-by-token, instead of blocking until
    the whole answer is ready (which is what synthesis_node()/gitrag_pipeline.invoke()
    still do). Yields raw text chunks as they arrive from Groq.
    """
    messages = build_synthesis_messages(state)
    for chunk in synthesis_llm.stream(messages):
        content = getattr(chunk, "content", "")
        if content:
            yield content