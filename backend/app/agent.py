"""The LangGraph agent (guide step 5 / Visual 1).

question -> retrieve -> grade documents --(relevant?)--> generate
                                   \--(weak/none)--> web_search -> generate
generate -> grade generation --(useful)--> END
                        \--(not grounded)--> generate (retry)
                        \--(not useful)----> web_search
A retry cap guarantees the graph always terminates.
"""

import logging
import os
from functools import lru_cache
from typing import TypedDict

from langchain_core.documents import Document
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import END, StateGraph

from .config import get_llm
from .graders import answers_question, grade_document, is_grounded
from .vectorstore import get_retriever

log = logging.getLogger(__name__)

MAX_RETRIES = 2          # regeneration attempts on "not grounded"
MAX_WEB_SEARCHES = 1     # web fallback attempts on "not useful"
TOP_K = int(os.getenv("TOP_K", "4"))


class GraphState(TypedDict):
    question: str
    documents: list[Document]
    generation: str
    steps: list[str]          # live trace shown by the frontend
    retries: int
    web_searches: int


# ---------------------------------------------------------------- nodes

def retrieve(state: GraphState) -> dict:
    docs = get_retriever(k=TOP_K).invoke(state["question"])
    return {"documents": docs,
            "steps": state["steps"] + [f"retrieve: {len(docs)} chunks"]}


def grade_documents(state: GraphState) -> dict:
    kept = [d for d in state["documents"]
            if grade_document(state["question"], d.page_content)]
    dropped = len(state["documents"]) - len(kept)
    return {"documents": kept,
            "steps": state["steps"] + [f"grade_documents: kept {len(kept)}, dropped {dropped}"]}


def web_search(state: GraphState) -> dict:
    from langchain_tavily import TavilySearch

    results = TavilySearch(max_results=3).invoke({"query": state["question"]})
    web_docs = [
        Document(page_content=r.get("content", ""),
                 metadata={"source": r.get("url", "web"), "type": "web"})
        for r in results.get("results", [])
    ]
    return {"documents": state["documents"] + web_docs,
            "web_searches": state["web_searches"] + 1,
            "steps": state["steps"] + [f"web_search: added {len(web_docs)} results"]}


_GEN_PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "Answer the question using ONLY the context below. Cite sources inline like "
     "[source, page]. If the context does not contain the answer, say you don't know."),
    ("human", "Context:\n{context}\n\nQuestion: {question}"),
])


def _format_docs(docs: list[Document]) -> str:
    parts = []
    for d in docs:
        src = d.metadata.get("source", "?")
        page = d.metadata.get("page")
        tag = f"[{src}, p.{page}]" if page else f"[{src}]"
        parts.append(f"{tag}\n{d.page_content}")
    return "\n\n---\n\n".join(parts) if parts else "(no context)"


def generate(state: GraphState) -> dict:
    answer = (_GEN_PROMPT | get_llm()).invoke({
        "context": _format_docs(state["documents"]),
        "question": state["question"],
    }).content
    return {"generation": answer,
            "steps": state["steps"] + ["generate"]}


# ---------------------------------------------------------------- routers

def route_after_grade(state: GraphState) -> str:
    if state["documents"] or state["web_searches"] >= MAX_WEB_SEARCHES:
        return "generate"
    return "web_search"


def route_after_generate(state: GraphState) -> str:
    docs_text = _format_docs(state["documents"])

    if not is_grounded(docs_text, state["generation"]):
        if state["retries"] < MAX_RETRIES:
            state["retries"] += 1
            state["steps"].append("grade_generation: not grounded -> regenerate")
            return "not_grounded"
        state["steps"].append("grade_generation: retry cap hit -> accept")
        return "useful"

    if answers_question(state["question"], state["generation"]):
        state["steps"].append("grade_generation: useful")
        return "useful"

    if state["web_searches"] < MAX_WEB_SEARCHES and os.getenv("TAVILY_API_KEY"):
        state["steps"].append("grade_generation: not useful -> web_search")
        return "not_useful"
    state["steps"].append("grade_generation: not useful, no fallback left -> accept")
    return "useful"


# ---------------------------------------------------------------- graph

def build_graph():
    g = StateGraph(GraphState)
    g.add_node("retrieve", retrieve)
    g.add_node("grade_documents", grade_documents)
    g.add_node("web_search", web_search)
    g.add_node("generate", generate)

    g.set_entry_point("retrieve")
    g.add_edge("retrieve", "grade_documents")
    g.add_conditional_edges("grade_documents", route_after_grade,
                            {"web_search": "web_search", "generate": "generate"})
    g.add_edge("web_search", "generate")
    g.add_conditional_edges("generate", route_after_generate,
                            {"useful": END,
                             "not_grounded": "generate",
                             "not_useful": "web_search"})
    return g.compile()


@lru_cache(maxsize=1)
def get_rag_app():
    return build_graph()


def run_agent(question: str) -> dict:
    result = get_rag_app().invoke({
        "question": question,
        "documents": [],
        "generation": "",
        "steps": [],
        "retries": 0,
        "web_searches": 0 if os.getenv("TAVILY_API_KEY") else 99,  # disable fallback w/o key
    })
    sources = sorted({
        (f"{d.metadata.get('source', '?')}"
         + (f" (p.{d.metadata['page']})" if d.metadata.get("page") else ""))
        for d in result["documents"]
    })
    return {"answer": result["generation"],
            "steps": result["steps"],
            "sources": sources}
