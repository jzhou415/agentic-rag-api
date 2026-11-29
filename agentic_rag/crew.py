"""The agent crew, adapted from the patchy631/ai-engineering-hub demo
(`deploy-agentic-rag/server.py`, MIT).

Demo behaviour preserved: a Researcher agent with web search and a Writer
agent that turns the research into a concise response. What changed for
production:

- The model is pinned explicitly (demo left CrewAI's default implicit).
- A local Ollama path is a real setting instead of a commented-out line.
- Crew construction is a pure function of Settings, so tests and the eval
  harness can build it without starting the server.
"""

from __future__ import annotations

from crewai import LLM, Agent, Crew, Task
from crewai_tools import TavilySearchTool

from .config import Settings
from .retrieval import Retriever
from .tools import make_corpus_tool


def build_llm(settings: Settings) -> LLM:
    if settings.use_ollama:
        return LLM(model=settings.ollama_model)
    return LLM(model=settings.llm_model)


def build_crew(settings: Settings, retriever: Retriever | None = None) -> Crew:
    """Build the Researcher + Writer crew.

    When a retriever is supplied, the Researcher also gets the corpus search
    tool and is instructed to consult the user's documents first, then the
    web. Without one (empty corpus), it behaves exactly like the demo:
    web search only.
    """
    llm = build_llm(settings)

    tools = []
    if retriever is not None:
        tools.append(make_corpus_tool(retriever))
    tools.append(TavilySearchTool())

    researcher = Agent(
        role="Researcher",
        goal="Research about the user's query and generate insights",
        backstory=(
            "You are a helpful assistant that can answer questions about the user's "
            "documents and the web. Search the local document corpus FIRST with "
            "search_corpus; use web search when the corpus has nothing relevant. "
            "Keep the source markers ([1], [2], ...) attached to the facts you find."
        ),
        verbose=True,
        tools=tools,
        llm=llm,
    )

    writer = Agent(
        role="Writer",
        goal="Use the available insights to write a concise and informative response to the user's query",
        backstory=(
            "You are a helpful assistant that can write a report about the user's query. "
            "Ground every claim in the research provided and cite sources as [1], [2], ... "
            "If the research does not support an answer, say so instead of inventing one."
        ),
        verbose=True,
        llm=llm,
    )

    researcher_task = Task(
        description="Research about the user's query and generate insights: {query}",
        expected_output="A concise and informative report about the user's query",
        agent=researcher,
    )

    writer_task = Task(
        description="Use the available insights to write a concise and informative response to the user's query: {query}",
        expected_output="A concise and informative response to the user's query",
        agent=writer,
    )

    return Crew(
        agents=[researcher, writer],
        tasks=[researcher_task, writer_task],
        verbose=True,
    )
