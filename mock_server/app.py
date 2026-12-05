"""Track C. Student-built mock of the instructor API (development only; never graded traffic).

GET /v1/session, GET /v1/bars?limit=, POST /v1/predictions, POST /v1/agent-events with
bearer auth, phases WAITING->OPEN->CLOSED->...->FINISHED, deadlines, 201/200/409/422/401
and injectable 429/503, malformed rows and regime shifts (mock_server.scenarios).
Run: uvicorn mock_server.app:app --port 8080
"""
from __future__ import annotations

from fastapi import FastAPI

app = FastAPI(title="mock instructor market API")
