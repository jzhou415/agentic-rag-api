# Project overview

This service is the Agentic RAG API. It answers questions using a two-agent
CrewAI crew: a Researcher agent and a Writer agent.

The Researcher searches two sources. First, it searches the local document
corpus with the search_corpus tool. Second, it searches the web with Tavily.
The Writer turns the research into a concise response and cites sources as
numbered markers like [1] and [2].

The API is served by LitServe. Clients send a POST request to /predict with
a JSON body containing a query field and an X-API-Key header.

## Production modules

The service has five production modules. Security is API-key authentication
plus per-key rate limiting. Guardrails screen inputs for prompt injection
and check outputs for citations. Observability is structured JSON logging
with optional OpenTelemetry tracing. Evaluation is a golden question set
with an LLM-as-judge harness. Deployment is a Docker image with a health
check and a GitHub Actions CI pipeline.

## Configuration

Settings come from environment variables. API_KEY sets the accepted API key.
TAVILY_API_KEY and OPENAI_API_KEY are the upstream credentials. CORPUS_DIR
is the document directory and defaults to corpus. CHROMA_DIR is the vector
store directory and defaults to data/chroma.
