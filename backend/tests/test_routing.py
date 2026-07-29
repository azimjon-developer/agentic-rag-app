"""Routing tests for the agent graph (guide submission checklist:
'routing is tested — happy path, web fallback, self-correction').

These mock the LLM graders and retriever, so they run with no API keys:
    cd backend && pip install pytest && pytest tests/ -v
"""

import os
import sys
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from langchain_core.documents import Document  # noqa: E402

from app import agent  # noqa: E402


def make_state(**kw):
    base = {"question": "q", "documents": [], "generation": "",
            "steps": [], "retries": 0, "web_searches": 0}
    base.update(kw)
    return base


def test_happy_path_routes_to_generate():
    state = make_state(documents=[Document(page_content="relevant")])
    assert agent.route_after_grade(state) == "generate"


def test_empty_docs_route_to_web_search():
    state = make_state(documents=[])
    assert agent.route_after_grade(state) == "web_search"


def test_web_search_cap_prevents_loop():
    state = make_state(documents=[], web_searches=agent.MAX_WEB_SEARCHES)
    assert agent.route_after_grade(state) == "generate"


@patch.object(agent, "is_grounded", return_value=True)
@patch.object(agent, "answers_question", return_value=True)
def test_useful_answer_ends(mock_ans, mock_gnd):
    state = make_state(generation="good answer",
                       documents=[Document(page_content="ctx")])
    assert agent.route_after_generate(state) == "useful"


@patch.object(agent, "is_grounded", return_value=False)
def test_not_grounded_regenerates(mock_gnd):
    state = make_state(generation="hallucinated", retries=0)
    assert agent.route_after_generate(state) == "not_grounded"
    assert state["retries"] == 1


@patch.object(agent, "is_grounded", return_value=False)
def test_retry_cap_terminates(mock_gnd):
    state = make_state(generation="still hallucinated", retries=agent.MAX_RETRIES)
    assert agent.route_after_generate(state) == "useful"  # cap hit -> accept, terminate


@patch.object(agent, "is_grounded", return_value=True)
@patch.object(agent, "answers_question", return_value=False)
def test_not_useful_falls_back_to_web(mock_ans, mock_gnd):
    with patch.dict(os.environ, {"TAVILY_API_KEY": "x"}):
        state = make_state(generation="off topic", web_searches=0)
        assert agent.route_after_generate(state) == "not_useful"


@patch.object(agent, "is_grounded", return_value=True)
@patch.object(agent, "answers_question", return_value=False)
def test_not_useful_terminates_when_fallback_exhausted(mock_ans, mock_gnd):
    with patch.dict(os.environ, {"TAVILY_API_KEY": "x"}):
        state = make_state(generation="off topic",
                           web_searches=agent.MAX_WEB_SEARCHES)
        assert agent.route_after_generate(state) == "useful"
