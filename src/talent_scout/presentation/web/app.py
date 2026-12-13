import json
import logging
import os
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from starlette.responses import Response
from starlette.types import Scope

from talent_scout.application.container import Application, build_application
from talent_scout.application.events import EventType, RunEvent
from talent_scout.application.service import ScoutService
from talent_scout.domain.errors import ConfigurationError, RunNotFoundError
from talent_scout.presentation.logging import configure_logging
from talent_scout.presentation.markdown import MarkdownBriefRenderer
from talent_scout.presentation.web.schemas import ResumeRunRequest, StartRunRequest

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / "static"
_REVALIDATE = {"Cache-Control": "no-cache"}
_renderer = MarkdownBriefRenderer()


class RevalidatingStaticFiles(StaticFiles):
    def file_response(
        self,
        full_path: str | os.PathLike[str],
        stat_result: os.stat_result,
        scope: Scope,
        status_code: int = 200,
    ) -> Response:
        response = super().file_response(full_path, stat_result, scope, status_code)
        response.headers.update(_REVALIDATE)
        return response


def _serialise(event: RunEvent) -> str:
    payload: dict[str, Any] = event.model_dump(mode="json", exclude_none=True)
    if event.type == EventType.COMPLETED and event.brief is not None:
        payload["markdown"] = _renderer.render(event.brief)
    return f"event: {event.type.value}\ndata: {json.dumps(payload, ensure_ascii=False)}\n\n"


def _stream(events: Iterator[RunEvent]) -> StreamingResponse:
    def body() -> Iterator[str]:
        for event in events:
            yield _serialise(event)

    return StreamingResponse(
        body(),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


def _service(request: Request) -> ScoutService:
    application: Application | None = request.app.state.application
    if application is None:
        raise HTTPException(status_code=503, detail=request.app.state.startup_error)
    return application.service


def create_app(application: Application | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        configure_logging(False)
        app.state.application = application
        app.state.startup_error = None
        if application is None:
            try:
                app.state.application = build_application()
            except ConfigurationError as error:
                logger.error("Configuration error: %s", error)
                app.state.startup_error = str(error)
        yield
        if app.state.application is not None:
            app.state.application.close()

    app = FastAPI(title="Talent Market Scout", version="1.0.0", lifespan=lifespan)
    app.mount("/static", RevalidatingStaticFiles(directory=STATIC_DIR), name="static")

    @app.exception_handler(RunNotFoundError)
    async def run_not_found(_: Request, error: RunNotFoundError) -> JSONResponse:
        return JSONResponse(status_code=404, content={"detail": str(error)})

    @app.exception_handler(ValueError)
    async def invalid_value(_: Request, error: ValueError) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": str(error)})

    @app.api_route("/", methods=["GET", "HEAD"], include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html", headers=_REVALIDATE)

    @app.get("/api/health")
    def health(request: Request) -> dict[str, Any]:
        ready = request.app.state.application is not None
        return {
            "status": "ok" if ready else "misconfigured",
            "detail": request.app.state.startup_error,
        }

    @app.post("/api/runs")
    def start_run(body: StartRunRequest, request: Request) -> StreamingResponse:
        service = _service(request)
        events = service.start(
            body.request,
            user_id=body.user_id,
            require_plan_approval=body.require_plan_approval,
        )
        return _stream(events)

    @app.post("/api/runs/{thread_id}/resume")
    def resume_run(thread_id: str, body: ResumeRunRequest, request: Request) -> StreamingResponse:
        return _stream(_service(request).resume(thread_id, body.response))

    @app.get("/api/runs/{thread_id}")
    def get_run(thread_id: str, request: Request) -> dict[str, Any]:
        snapshot = _service(request).snapshot(thread_id)
        payload = snapshot.model_dump(mode="json", exclude_none=True)
        if snapshot.brief is not None:
            payload["markdown"] = _renderer.render(snapshot.brief)
        return payload

    @app.get("/api/runs/{thread_id}/brief.md", response_class=PlainTextResponse)
    def get_markdown(thread_id: str, request: Request) -> PlainTextResponse:
        snapshot = _service(request).snapshot(thread_id)
        if snapshot.brief is None:
            raise HTTPException(status_code=409, detail="The run has not produced a brief yet.")
        return PlainTextResponse(_renderer.render(snapshot.brief), media_type="text/markdown")

    return app
