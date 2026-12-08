import pytest
from src.agent.gitrag_pipeline import gitrag_pipeline, GitRAGState


def test_intent_classification():
    """Tests that high-level questions trigger valid intent classification."""
    state: GitRAGState = {
        "user_query": "what is this repository about",
        "intent": "",
        "retrieved_code": [],
        "retrieved_graph": [],
        "final_response": ""
    }
    
    result = gitrag_pipeline.invoke(state)
    assert result["intent"] in ["explain", "find_bugs", "fix_bug"]
    assert len(result["final_response"]) > 0


def test_retrieval_and_synthesis():
    """Tests end-to-end execution of the GitRAG LangGraph pipeline."""
    result = gitrag_pipeline.invoke({"user_query": "explain article views"})
    
    assert "user_query" in result
    assert "retrieved_code" in result
    assert "final_response" in result
    assert isinstance(result["final_response"], str)