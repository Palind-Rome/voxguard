"""Start the local service with uvicorn backend.main:app."""

from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool

from voxguard.inference.predictor import Predictor

from .audio import decode_audio, read_sample
from .routes import create_router

WEB_DIST = Path(__file__).resolve().parents[1] / "web/dist"
BUNDLED_FRONTEND = Path(__file__).resolve().parent / "static"


def frontend_directory() -> Path:
    """Use a local Vite build when present, otherwise serve the bundled Studio."""
    for directory in (WEB_DIST, BUNDLED_FRONTEND):
        if (directory / "index.html").is_file() and (directory / "assets").is_dir():
            return directory
    raise RuntimeError("Studio assets are missing. Restore backend/static or build the web app.")


def create_app(mode: str | None = None) -> FastAPI:
    frontend = frontend_directory()
    predictor = Predictor(mode)

    def warm_mock():
        filename, data, _ = read_sample("mock", "mock-reference")
        predictor.analyze(decode_audio(data, filename), filename)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if predictor.mode == "mock":
            await run_in_threadpool(warm_mock)
        yield

    application = FastAPI(title="VoxGuard Acoustic Forensics Studio", lifespan=lifespan)
    application.add_middleware(
        CORSMiddleware,
        allow_origin_regex=r"https?://(?:localhost|127\.0\.0\.1|\[::1\])(?::\d+)?",
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
        expose_headers=["X-Processing-Time-Ms"],
    )

    @application.middleware("http")
    async def time_request(request: Request, call_next):
        start = perf_counter()
        response = await call_next(request)
        response.headers["X-Processing-Time-Ms"] = f"{(perf_counter() - start) * 1000:.2f}"
        return response

    application.include_router(create_router(predictor))
    application.mount("/assets", StaticFiles(directory=frontend / "assets"), name="studio_assets")

    @application.get("/", include_in_schema=False)
    @application.get("/index.html", include_in_schema=False)
    def studio():
        return FileResponse(frontend / "index.html")

    return application


app = create_app()
