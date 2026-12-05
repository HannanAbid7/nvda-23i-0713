PY ?= python
COMPOSE ?= docker compose

.PHONY: test train test-docker train-docker up down logs ps

# Local (venv) targets
test:
	$(PY) -m pytest

train:
	$(PY) scripts/train.py

# Same commands inside the deployment image (uses the mounted /data CSV and named volumes)
test-docker:
	$(COMPOSE) run --rm --no-deps app python -m pytest

train-docker:
	$(COMPOSE) run --rm app python scripts/train.py

up:
	$(COMPOSE) up --build -d

down:
	$(COMPOSE) down

ps:
	$(COMPOSE) ps

logs:
	$(COMPOSE) logs -f app
