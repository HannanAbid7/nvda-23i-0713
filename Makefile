PY ?= python

.PHONY: test train up down logs

test:
	$(PY) -m pytest

train:
	$(PY) scripts/train.py

up:
	docker compose up --build -d

down:
	docker compose down

logs:
	docker compose logs -f app
