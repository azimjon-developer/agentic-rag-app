"""LLM graders (the diamonds in Visual 1).

Each grader uses llm.with_structured_output(YesNo) so every decision is a
reliable binary — no parsing of free text.
"""

from functools import lru_cache

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field

from .config import get_llm


class YesNo(BaseModel):
    """A binary grade."""
    binary_score: str = Field(description="'yes' or 'no'")


def _yes(result: YesNo) -> bool:
    return result.binary_score.strip().lower().startswith("y")


@lru_cache(maxsize=1)
def _doc_grader():
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are grading whether a retrieved document chunk is relevant to a user question. "
         "It is relevant if it contains keywords or semantic meaning that helps answer the question. "
         "Answer 'yes' or 'no'."),
        ("human", "Document:\n{document}\n\nQuestion: {question}"),
    ])
    return prompt | get_llm().with_structured_output(YesNo)


@lru_cache(maxsize=1)
def _hallucination_grader():
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are grading whether an answer is grounded in the provided evidence. "
         "'yes' means every factual claim in the answer is supported by the evidence."),
        ("human", "Evidence:\n{documents}\n\nAnswer:\n{generation}"),
    ])
    return prompt | get_llm().with_structured_output(YesNo)


@lru_cache(maxsize=1)
def _answer_grader():
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are grading whether an answer actually resolves the user's question. "
         "'yes' means the question is addressed; 'no' means it is dodged or off-topic."),
        ("human", "Question: {question}\n\nAnswer:\n{generation}"),
    ])
    return prompt | get_llm().with_structured_output(YesNo)


def grade_document(question: str, document: str) -> bool:
    return _yes(_doc_grader().invoke({"question": question, "document": document}))


def is_grounded(documents: str, generation: str) -> bool:
    return _yes(_hallucination_grader().invoke({"documents": documents,
                                                "generation": generation}))


def answers_question(question: str, generation: str) -> bool:
    return _yes(_answer_grader().invoke({"question": question,
                                         "generation": generation}))
