"""AI Factory API. OpenAPI docs at /api/docs."""
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from sqlalchemy import select

from .config import settings
from .db import SessionLocal, engine
from .models import Base, Role, User
from .routers import auth, dashboard, datasets, demo, llm, orch, pipeline, projects, training, users
from .security import DEFAULT_QUOTAS, hash_password

@asynccontextmanager
async def lifespan(_app):
    startup()
    yield


app = FastAPI(lifespan=lifespan, title="AI Factory", version="1.4.0", docs_url="/api/docs", openapi_url="/api/openapi.json",
              description="Training platform and GPU orchestration for NVIDIA DGX: users, datasets, training, GPU sessions, MIG, metering.")
app.add_middleware(CORSMiddleware, allow_origins=[o.strip() for o in settings.cors_origins.split(",") if o.strip()],
                   allow_credentials=True, allow_methods=["*"], allow_headers=["*"])
for r in (auth, users, projects, datasets, training, dashboard, orch, pipeline, llm, demo):
    app.include_router(r.router)


def startup():
    weak = settings.jwt_secret in ("change-me", "") or len(settings.jwt_secret) < 32
    if weak and not settings.database_url.startswith("sqlite"):
        raise RuntimeError("Set AIF_JWT_SECRET to a random string of 32+ characters before running with PostgreSQL.")
    for sub in ("datasets", "checkpoints", "tmp"):
        (Path(settings.storage_dir) / sub).mkdir(parents=True, exist_ok=True)
    if settings.database_url.startswith("sqlite"):
        Base.metadata.create_all(engine)  # Postgres uses Alembic migrations (see README)
    with SessionLocal() as db:
        if not db.scalar(select(User).where(User.role == Role.super_admin)):
            gq, cj, sq = DEFAULT_QUOTAS[Role.super_admin]
            db.add(User(email=settings.admin_email.lower(), full_name="Super Administrator", department="AI Factory",
                        password_hash=hash_password(settings.admin_password), role=Role.super_admin,
                        gpu_quota_hours=gq, max_concurrent_jobs=cj, storage_quota_mb=sq))
            db.commit()
        from .orch.seed import seed
        seed(db)
        if settings.simulate:
            from .orch.sim import ensure_fleet, tick
            ensure_fleet(db, settings.sim_machines)
            tick(db)


@app.get("/api/health")
def health():
    return {"ok": True, "version": app.version}


# Simulation mode: a browser-only JupyterLab (JupyterLite, Python runs in the visitor's browser) that
# simulated sessions open, so demos have a working notebook without GPUs. Built into the API image.
LITE = Path(__file__).resolve().parent.parent / "static_lite"
if LITE.is_dir():
    app.mount("/session-lite", StaticFiles(directory=LITE, html=True), name="session-lite")

STATIC = Path(__file__).resolve().parent.parent / "static"
if STATIC.is_dir():
    app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")

    @app.get("/{path:path}", include_in_schema=False)
    def spa(path: str):
        if path.startswith("api/"):
            from fastapi import HTTPException
            raise HTTPException(404, "Not found")
        f = STATIC / path
        return FileResponse(f if path and f.is_file() and STATIC in f.resolve().parents else STATIC / "index.html")
