"""Start the local service with uvicorn backend.main:app."""

from contextlib import asynccontextmanager
from time import perf_counter

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from voxguard.inference.predictor import Predictor

from .audio import decode_audio, read_sample
from .routes import create_router


def create_app(mode: str | None = None) -> FastAPI:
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
    return application


app = create_app()
