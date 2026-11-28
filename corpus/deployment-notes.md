# Deployment notes

The service ships as a Docker image built from the Dockerfile in the
project root. The image uses Python 3.12 slim, installs dependencies from
requirements.txt, and runs server.py as a non-root user.

LitServe exposes a health endpoint at GET /health. The Dockerfile defines a
HEALTHCHECK against that endpoint so orchestrators only route traffic to
ready workers.

Local development uses docker compose. Run `docker compose up --build` to
start the API on port 8000. The Chroma vector store is persisted through a
volume mounted at /app/data so the indexed corpus survives restarts.

The GitHub Actions workflow runs linting, unit tests, and a Docker build on
every push to main. The evaluation gate runs only when the OPENAI_API_KEY
and SERPER_API_KEY secrets are configured.
