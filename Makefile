PY ?= python

.PHONY: install sample pipeline train score api dashboard test docker-up docker-rebuild

install:
	$(PY) -m pip install -r requirements-dev.txt

sample:
	$(PY) -m src.pipeline --source sample

pipeline:
	$(PY) -m src.pipeline

train:
	$(PY) -m src.train

score:
	$(PY) -m src.score

api:
	$(PY) -m uvicorn api.main:app --reload --port 8000

dashboard:
	API_URL=http://127.0.0.1:8000 $(PY) -m streamlit run app/dashboard.py

test:
	$(PY) -m pytest

docker-up:
	docker compose up --build

docker-rebuild:
	docker compose run --rm pipeline python -m src.pipeline --source auto
