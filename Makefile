.PHONY: run test lint eval ingest docker-build docker-up

run:
	python server.py

ingest:
	python ingest.py --docs ./corpus

test:
	python -m pytest -q

lint:
	ruff check .

eval:
	python -m eval.run_eval --api-key "$${API_KEY}"

eval-direct:
	python -m eval.run_eval --direct

docker-build:
	docker build -t agentic-rag-api .

docker-up:
	docker compose up --build
