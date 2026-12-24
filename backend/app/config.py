from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_prefix="AIF_", extra="ignore")

    database_url: str = "sqlite:///./aifactory.db"          # Postgres in Docker: postgresql+psycopg://...
    storage_dir: Path = Path("./storage")
    jwt_secret: str = "change-me"
    jwt_minutes: int = 12 * 60
    admin_email: str = "admin@aifactory.local"
    admin_password: str = "ChangeMe!123"
    allow_self_registration: bool = True
    max_upload_mb: int = 2048
    cors_origins: str = "http://localhost:5173,http://localhost:8080"
    mlflow_tracking_uri: str = ""                             # e.g. http://mlflow:5000
    worker_poll_seconds: float = 2.0
    cookie_secure: bool = False                               # set true behind HTTPS
    simulate: bool = False                                    # labelled simulated DGX fleet (no hardware)
    sim_machines: int = 2
    agent_bootstrap_token: str = ""                           # shared secret DGX agents use to register
    metrics_token: str = ""                                   # optional bearer token for /metrics
    sim_upstream: str = "api:8000"                            # where nginx reaches the API for simulated sessions
    samples_dir: str = str(Path(__file__).resolve().parents[2] / "samples" / "datasets")  # sample datasets for the demo
    local_serving: bool = True                                # allow serving ONNX models with ONNX Runtime inside AI Factory
    triton_url: str = ""                                      # Triton HTTP endpoint, e.g. http://triton:8000 (GPU servers)
    triton_repo: str = ""                                     # model repository shared with Triton (default <storage>/triton_models)
    llm_url: str = ""                                         # OpenAI-compatible LLM server on the DGX, e.g. http://llm:8000/v1
    llm_api_key: str = ""                                     # optional bearer token for that server


settings = Settings()
