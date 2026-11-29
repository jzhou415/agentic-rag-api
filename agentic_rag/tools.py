"""CrewAI tool wrapping the corpus retriever.

The Researcher agent gets this tool alongside Tavily web search: it answers
from the user's own documents first, and falls back to the web when the
corpus has nothing. The tool returns numbered, citable chunks — the Writer
is instructed to cite them as [n], which is exactly what the output
guardrail check looks for.
"""

from __future__ import annotations

from crewai.tools import tool

from .retrieval import Retriever, format_for_prompt


def make_corpus_tool(retriever: Retriever):  # type: ignore[no-untyped-def]
    @tool("search_corpus")
    def search_corpus(query: str) -> str:
        """Search the local document corpus for passages relevant to the query.
        Use this FIRST for any question the user's documents might answer.
        Returns numbered passages with their source file and page; cite them
        as [1], [2], ... in your answer. If the corpus is empty, says so.
        """
        chunks = retriever.retrieve(query)
        if not chunks:
            return (
                "The local document corpus has no relevant passages for this query "
                "(it may be empty — run `python ingest.py` to index documents)."
            )
        return format_for_prompt(chunks)

    return search_corpus
