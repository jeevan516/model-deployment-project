"""Public demo: the page at /, its data files under /data, and a small JSON API under /api.

Reads demo_bundle/ (src/demo_bundle.py), or DEMO_BUNDLE. A visitor picks two zones and a time;
the distance is the median of real January 2025 trips on that route, so nobody has to guess
miles. The page predicts in the browser from the exported trees (data/models.b64, see
src/web_model.py), so it also runs as a static Hugging Face Space. /api/predict/route gives the
same answer from the Python model and is rate limited because it runs on one small CPU.
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime
from functools import cache
from pathlib import Path

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

from app.schemas import Trip

STATIC_DIR = Path(__file__).resolve().parent / "static"
PER_CLIENT_PER_MINUTE = 30
ALL_CLIENTS_PER_MINUTE = 600

# Files the page reads from data/ (the Hugging Face Space serves the same files statically)
WEB_FILES = ("zones.json", "routes.json", "model_card.json", "drift.json", "monitoring.json",
             "models.json", "models.b64")

router = APIRouter(prefix="/api", tags=["demo"])
data_router = APIRouter(prefix="/data", include_in_schema=False)


def bundle_dir() -> Path:
    return Path(os.getenv("DEMO_BUNDLE", Path(__file__).resolve().parents[1] / "demo_bundle"))


@cache
def bundle(name: str):
    path = bundle_dir() / name
    if not path.exists():
        raise HTTPException(503, f"Demo data missing ({name}). Build it: uv run python -m src.demo_bundle")
    return json.loads(path.read_text(encoding="utf-8"))


def clear_cache() -> None:
    bundle.cache_clear()


class RouteTrip(BaseModel):
    pickup: int = Field(ge=1, le=265, examples=[132])
    dropoff: int = Field(ge=1, le=265, examples=[161])
    pickup_datetime: datetime = Field(examples=["2025-01-17T17:00:00"])


class _Limiter:
    """Sliding one-minute window per client and for everyone together (in memory, one process)."""

    def __init__(self, per_client: int, total: int):
        self.per_client, self.total = per_client, total
        self.hits: dict[str, deque] = defaultdict(deque)
        self.all: deque = deque()
        self.lock = threading.Lock()

    def allow(self, client: str, now: float | None = None) -> bool:
        now = time.monotonic() if now is None else now
        with self.lock:
            for q in (self.hits[client], self.all):
                while q and now - q[0] > 60:
                    q.popleft()
            if len(self.hits[client]) >= self.per_client or len(self.all) >= self.total:
                return False
            self.hits[client].append(now)
            self.all.append(now)
            return True


limiter = _Limiter(PER_CLIENT_PER_MINUTE, ALL_CLIENTS_PER_MINUTE)


def client_key(request: Request) -> str:
    """Client address for rate limiting.

    The last X-Forwarded-For entry is the one our own proxy appended; earlier entries come
    from the client and can be forged to dodge the per-client limit.
    """
    forwarded = request.headers.get("x-forwarded-for", "")
    return forwarded.split(",")[-1].strip() or (request.client.host if request.client else "unknown")


async def rate_limit(request: Request, call_next):
    if request.url.path.startswith("/api/predict") and not limiter.allow(client_key(request)):
        return JSONResponse({"detail": "Too many predictions; try again in a minute."}, status_code=429)
    response = await call_next(request)
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if not request.url.path.startswith(("/api", "/docs", "/openapi")):
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self' data:; style-src 'self'; script-src 'self'; "
            "connect-src 'self'; base-uri 'none'; form-action 'none'; frame-ancestors *",
        )
    return response


def route(pickup: int, dropoff: int) -> tuple[float, int]:
    found = bundle("routes.json").get(f"{pickup}-{dropoff}")
    if found is None:
        raise HTTPException(404, "No distance is known for this pair of zones.")
    return float(found[0]), int(found[1])


@router.get("/ready")
def ready() -> dict:
    from app.main import get_model, get_range_models

    get_model()
    return {"ready": True, "ranges": get_range_models() is not None}


@router.get("/zones")
def zones() -> list[dict]:
    return bundle("zones.json")


@router.get("/distance")
def distance(pickup: int, dropoff: int) -> dict:
    miles, trips = route(pickup, dropoff)
    return {"pickup": pickup, "dropoff": dropoff, "miles": miles, "trips": trips}


@router.post("/predict/route")
def predict_route(body: RouteTrip) -> dict:
    from app.main import _predict

    miles, trips = route(body.pickup, body.dropoff)
    p = _predict([Trip(PULocationID=body.pickup, DOLocationID=body.dropoff, trip_distance=miles,
                       pickup_datetime=body.pickup_datetime)])[0]
    return {**p.model_dump(), "miles": miles, "trips_on_route": trips}


@data_router.get("/{name}")
def data_file(name: str) -> FileResponse:
    if name not in WEB_FILES:
        raise HTTPException(404, "Not found")
    path = bundle_dir() / name
    if not path.exists():
        raise HTTPException(503, f"Demo data missing ({name}). Build it: uv run python -m src.demo_bundle")
    return FileResponse(path)


@router.get("/model")
def model_card() -> dict:
    return bundle("model_card.json")


@router.get("/monitoring")
def monitoring() -> dict:
    return {"drift": bundle("drift.json"), "daily": bundle("monitoring.json")}
