"""The REST API. Start it with `inventory-agent serve`."""

import datetime
import logging
from functools import lru_cache
from typing import Annotated, Any

from fastapi import Depends, FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field
from sqlalchemy import Engine
from sqlalchemy.exc import SQLAlchemyError

from inventory_agent.config import get_settings
from inventory_agent.db import make_engine
from inventory_agent.query import build_facade
from inventory_agent.query.clients.base import LLMError
from inventory_agent.query.facade import QueryFacade
from inventory_agent.services.sales import get_daily_sales

logger = logging.getLogger(__name__)

app = FastAPI(title="Inventory agent API")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["GET"])


@lru_cache
def get_engine() -> Engine:
    return make_engine()


@lru_cache
def get_facade() -> QueryFacade:
    return build_facade(get_engine(), get_settings())


@app.exception_handler(LLMError)
def ai_error(request: Request, error: LLMError) -> JSONResponse:
    return JSONResponse({"status": "error", "message": str(error)}, 503)


@app.exception_handler(SQLAlchemyError)
def database_error(request: Request, error: SQLAlchemyError) -> JSONResponse:
    # Details go to the log only, because they can name the database user and host.
    logger.error("Database error on %s", request.url.path, exc_info=error)
    return JSONResponse({"status": "error", "message": "The database request failed."}, 500)


@app.get("/api/sales")
def read_sales(
    engine: Annotated[Engine, Depends(get_engine)],
    store: int | None = None,
    family: str | None = None,
    start: datetime.date | None = None,
    end: datetime.date | None = None,
    limit: Annotated[int, Query(ge=1, le=10_000)] = 1000,
) -> dict[str, Any]:
    # One row more than asked for shows whether there are others.
    rows = get_daily_sales(engine, store, family, start, end, limit + 1)
    if not rows:
        return {
            "status": "not_found",
            "message": "No sales records match your criteria.",
            "data": [],
        }
    data = rows[:limit]
    return {"status": "success", "count": len(data), "more": len(rows) > limit, "data": data}


class Question(BaseModel):
    question: str = Field(min_length=1, max_length=2000)


@app.post("/api/ask")
async def ask(
    body: Question, facade: Annotated[QueryFacade, Depends(get_facade)]
) -> dict[str, Any]:
    answer = await facade.run(body.question)
    if answer.status == "failed":
        raise LLMError(answer.text)
    return {
        "status": answer.status,
        "answer": answer.text,
        "tool_calls": answer.tool_calls,
        "model": answer.model,
        "seconds": answer.seconds,
    }
