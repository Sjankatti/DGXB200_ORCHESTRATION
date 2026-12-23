"""Database schema for the whole AI Factory (all six phases).

Phase 1 uses: users, projects, project_members, datasets, dataset_versions,
training_jobs, job_metrics, models, model_versions, gpu_devices, audit_logs, api_keys.
Later phases add rows to the remaining tables; the schema is created once so that
migrations stay linear.
"""
import enum
from datetime import datetime, timezone

from sqlalchemy import (JSON, BigInteger, Boolean, DateTime, Enum, Float, ForeignKey, Index, Integer, String, Text,
                        UniqueConstraint, text)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def now():
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Role(str, enum.Enum):
    super_admin = "super_admin"
    factory_admin = "factory_admin"
    faculty = "faculty"
    research_scholar = "research_scholar"
    student = "student"
    developer = "developer"
    industry_partner = "industry_partner"
    guest = "guest"


class JobStatus(str, enum.Enum):
    queued = "queued"
    running = "running"
    succeeded = "succeeded"
    failed = "failed"
    cancelled = "cancelled"


class TaskType(str, enum.Enum):
    tabular_classification = "tabular_classification"
    tabular_regression = "tabular_regression"
    image_classification = "image_classification"
    object_detection = "object_detection"
    text_classification = "text_classification"
    nlp = "nlp"
    audio_classification = "audio_classification"
    time_series_forecasting = "time_series_forecasting"
    llm_instruction = "llm_instruction"


# ------------------------------------------------------------------ users & access
class User(Base):
    __tablename__ = "users"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(200), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(200))
    department: Mapped[str] = mapped_column(String(200), default="")
    password_hash: Mapped[str] = mapped_column(String(200))
    role: Mapped[Role] = mapped_column(Enum(Role, native_enum=False, length=40), default=Role.student)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True)
    gpu_quota_hours: Mapped[float] = mapped_column(Float, default=10.0)
    gpu_hours_used: Mapped[float] = mapped_column(Float, default=0.0)
    max_concurrent_jobs: Mapped[int] = mapped_column(Integer, default=1)
    storage_quota_mb: Mapped[int] = mapped_column(Integer, default=2048)
    storage_used_mb: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    last_login_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Project(Base):
    __tablename__ = "projects"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    description: Mapped[str] = mapped_column(Text, default="")
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    owner = relationship("User")
    members = relationship("ProjectMember", cascade="all, delete-orphan", back_populates="project")


class ProjectMember(Base):
    __tablename__ = "project_members"
    __table_args__ = (UniqueConstraint("project_id", "user_id"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    access: Mapped[str] = mapped_column(String(20), default="editor")  # viewer | editor | owner
    project = relationship("Project", back_populates="members")
    user = relationship("User")


class ApiKey(Base):
    __tablename__ = "api_keys"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"), nullable=True)
    name: Mapped[str] = mapped_column(String(100))
    prefix: Mapped[str] = mapped_column(String(12), index=True)
    key_hash: Mapped[str] = mapped_column(String(200))
    rate_limit_per_min: Mapped[int] = mapped_column(Integer, default=60)
    revoked: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class AuditLog(Base):
    __tablename__ = "audit_logs"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    action: Mapped[str] = mapped_column(String(80), index=True)
    target_type: Mapped[str] = mapped_column(String(40), default="")
    target_id: Mapped[str] = mapped_column(String(40), default="")
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    ip: Mapped[str] = mapped_column(String(64), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


# ------------------------------------------------------------------ datasets
class Dataset(Base):
    __tablename__ = "datasets"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(200))
    task: Mapped[TaskType] = mapped_column(Enum(TaskType, native_enum=False, length=40))
    kind: Mapped[str] = mapped_column(String(20))  # tabular | images | text | audio | json
    visibility: Mapped[str] = mapped_column(String(20), default="project")  # project | public
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    versions = relationship("DatasetVersion", cascade="all, delete-orphan", order_by="DatasetVersion.version")


class DatasetVersion(Base):
    __tablename__ = "dataset_versions"
    __table_args__ = (UniqueConstraint("dataset_id", "version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    dataset_id: Mapped[int] = mapped_column(ForeignKey("datasets.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    path: Mapped[str] = mapped_column(String(500))
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    n_rows: Mapped[int] = mapped_column(Integer, default=0)       # rows or files
    target_column: Mapped[str | None] = mapped_column(String(200), nullable=True)
    stats: Mapped[dict] = mapped_column(JSON, default=dict)
    split: Mapped[dict] = mapped_column(JSON, default=dict)       # {"train": [...], "val": [...], "test": [...]} indices
    note: Mapped[str] = mapped_column(String(300), default="")
    parent_version: Mapped[int | None] = mapped_column(Integer, nullable=True)
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


# ------------------------------------------------------------------ training
class TrainingJob(Base):
    __tablename__ = "training_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    dataset_version_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    name: Mapped[str] = mapped_column(String(200))
    task: Mapped[TaskType] = mapped_column(Enum(TaskType, native_enum=False, length=40))
    architecture: Mapped[str] = mapped_column(String(60))
    hyperparams: Mapped[dict] = mapped_column(JSON, default=dict)
    gpu_index: Mapped[int | None] = mapped_column(Integer, nullable=True)  # None = CPU
    session_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)  # GPU session that runs it, if any
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus, native_enum=False, length=20), default=JobStatus.queued, index=True)
    progress: Mapped[float] = mapped_column(Float, default=0.0)
    message: Mapped[str] = mapped_column(Text, default="")
    device: Mapped[str] = mapped_column(String(120), default="")
    final_metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    checkpoint_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    mlflow_run_id: Mapped[str | None] = mapped_column(String(64), nullable=True)
    cancel_requested: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    metrics = relationship("JobMetric", cascade="all, delete-orphan", order_by="JobMetric.epoch")


class JobMetric(Base):
    __tablename__ = "job_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    job_id: Mapped[int] = mapped_column(ForeignKey("training_jobs.id", ondelete="CASCADE"), index=True)
    epoch: Mapped[int] = mapped_column(Integer)
    train_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    val_loss: Mapped[float | None] = mapped_column(Float, nullable=True)
    accuracy: Mapped[float | None] = mapped_column(Float, nullable=True)
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_util: Mapped[float | None] = mapped_column(Float, nullable=True)
    gpu_mem_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    seconds: Mapped[float] = mapped_column(Float, default=0.0)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


# ------------------------------------------------------------------ model registry (Phase 1 writes, Phases 2-3 extend)
class RegisteredModel(Base):
    __tablename__ = "models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    name: Mapped[str] = mapped_column(String(200))
    task: Mapped[TaskType] = mapped_column(Enum(TaskType, native_enum=False, length=40))
    architecture: Mapped[str] = mapped_column(String(60))
    owner_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    licence: Mapped[str] = mapped_column(String(100), default="internal")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    versions = relationship("ModelVersion", cascade="all, delete-orphan", order_by="ModelVersion.version")


class ModelVersion(Base):
    __tablename__ = "model_versions"
    __table_args__ = (UniqueConstraint("model_id", "version"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_id: Mapped[int] = mapped_column(ForeignKey("models.id", ondelete="CASCADE"))
    version: Mapped[int] = mapped_column(Integer)
    training_job_id: Mapped[int | None] = mapped_column(ForeignKey("training_jobs.id", ondelete="SET NULL"), nullable=True)
    framework_format: Mapped[str] = mapped_column(String(20))  # pytorch | sklearn | onnx | tensorrt
    path: Mapped[str] = mapped_column(String(500))
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    io_spec: Mapped[dict] = mapped_column(JSON, default=dict)  # input/output names, shapes, classes
    stage: Mapped[str] = mapped_column(String(20), default="none")  # none | staging | production | archived
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class OnnxExport(Base):  # Phase 2
    __tablename__ = "onnx_exports"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id", ondelete="CASCADE"))
    opset: Mapped[int] = mapped_column(Integer, default=17)
    dynamic_batch: Mapped[bool] = mapped_column(Boolean, default=True)
    input_shape: Mapped[list] = mapped_column(JSON, default=list)
    path: Mapped[str] = mapped_column(String(500), default="")
    valid: Mapped[bool] = mapped_column(Boolean, default=False)
    max_abs_diff: Mapped[float | None] = mapped_column(Float, nullable=True)
    log: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus, native_enum=False, length=20), default=JobStatus.queued)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    graph: Mapped[dict] = mapped_column(JSON, default=dict)  # inputs/outputs: name, Triton data type, dims
    label_agreement: Mapped[float | None] = mapped_column(Float, nullable=True)
    ort_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    size_bytes: Mapped[int] = mapped_column(BigInteger, default=0)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class TensorRTEngine(Base):  # Phase 2
    __tablename__ = "tensorrt_engines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    onnx_export_id: Mapped[int] = mapped_column(ForeignKey("onnx_exports.id", ondelete="CASCADE"))
    precision: Mapped[str] = mapped_column(String(10), default="fp16")
    profile: Mapped[dict] = mapped_column(JSON, default=dict)  # min/opt/max shapes
    gpu_name: Mapped[str] = mapped_column(String(120), default="")
    trt_version: Mapped[str] = mapped_column(String(40), default="")
    path: Mapped[str] = mapped_column(String(500), default="")
    benchmark: Mapped[dict] = mapped_column(JSON, default=dict)  # latency/throughput/memory/accuracy per runtime
    log: Mapped[str] = mapped_column(Text, default="")
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus, native_enum=False, length=20), default=JobStatus.queued)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    max_batch: Mapped[int] = mapped_column(Integer, default=64)
    gpu_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class Deployment(Base):  # Phase 3
    __tablename__ = "deployments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    model_version_id: Mapped[int] = mapped_column(ForeignKey("model_versions.id", ondelete="CASCADE"))
    triton_name: Mapped[str] = mapped_column(String(120), unique=True)
    backend: Mapped[str] = mapped_column(String(30))  # onnxruntime | tensorrt | pytorch | python
    config: Mapped[dict] = mapped_column(JSON, default=dict)  # max_batch, dynamic batching, instances
    status: Mapped[str] = mapped_column(String(20), default="stopped")
    created_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    onnx_export_id: Mapped[int | None] = mapped_column(ForeignKey("onnx_exports.id", ondelete="SET NULL"), nullable=True)
    engine_id: Mapped[int | None] = mapped_column(ForeignKey("tensorrt_engines.id", ondelete="SET NULL"), nullable=True)
    message: Mapped[str] = mapped_column(Text, default="")


class InferenceLog(Base):  # Phase 3
    __tablename__ = "inference_logs"
    id: Mapped[int] = mapped_column(BigInteger().with_variant(Integer, "sqlite"), primary_key=True)
    deployment_id: Mapped[int | None] = mapped_column(ForeignKey("deployments.id", ondelete="SET NULL"), nullable=True)
    llm_model_id: Mapped[int | None] = mapped_column(ForeignKey("llm_models.id", ondelete="SET NULL"), nullable=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id", ondelete="SET NULL"), nullable=True)
    latency_ms: Mapped[float] = mapped_column(Float, default=0.0)
    tokens_in: Mapped[int] = mapped_column(Integer, default=0)
    tokens_out: Mapped[int] = mapped_column(Integer, default=0)
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)


class LLMModel(Base):  # Phase 4
    __tablename__ = "llm_models"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200))
    hf_repo: Mapped[str] = mapped_column(String(200))
    params_b: Mapped[float] = mapped_column(Float, default=0.0)
    licence: Mapped[str] = mapped_column(String(100), default="")
    quantization: Mapped[str] = mapped_column(String(20), default="none")
    engine: Mapped[str] = mapped_column(String(30), default="transformers")  # transformers | vllm | tensorrt_llm | ollama | nim
    gpu_index: Mapped[int | None] = mapped_column(Integer, nullable=True)
    max_context: Mapped[int] = mapped_column(Integer, default=4096)
    status: Mapped[str] = mapped_column(String(20), default="registered")
    base_model_id: Mapped[int | None] = mapped_column(ForeignKey("llm_models.id"), nullable=True)
    adapter_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class FineTuneJob(Base):  # Phase 5
    __tablename__ = "finetune_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    project_id: Mapped[int] = mapped_column(ForeignKey("projects.id", ondelete="CASCADE"))
    base_model_id: Mapped[int] = mapped_column(ForeignKey("llm_models.id"))
    dataset_version_id: Mapped[int] = mapped_column(ForeignKey("dataset_versions.id"))
    method: Mapped[str] = mapped_column(String(20), default="qlora")  # full | lora | qlora
    config: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[JobStatus] = mapped_column(Enum(JobStatus, native_enum=False, length=20), default=JobStatus.queued)
    metrics: Mapped[dict] = mapped_column(JSON, default=dict)
    output_model_id: Mapped[int | None] = mapped_column(ForeignKey("llm_models.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class GpuDevice(Base):  # one physical GPU in one DGX machine (orchestration)
    __tablename__ = "gpu_devices"
    __table_args__ = (UniqueConstraint("machine_id", "index"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("dgx_machines.id", ondelete="CASCADE"), nullable=True, index=True)
    index: Mapped[int] = mapped_column(Integer)
    name: Mapped[str] = mapped_column(String(120))
    uuid: Mapped[str] = mapped_column(String(80), default="", index=True)
    memory_total_mb: Mapped[int] = mapped_column(Integer, default=0)
    driver: Mapped[str] = mapped_column(String(40), default="")
    cuda: Mapped[str] = mapped_column(String(20), default="")
    mig_capable: Mapped[bool] = mapped_column(Boolean, default=False)
    mig_enabled: Mapped[bool] = mapped_column(Boolean, default=False)
    mig_pending: Mapped[bool | None] = mapped_column(Boolean, nullable=True)
    status: Mapped[str] = mapped_column(String(20), default="available")  # available | reconfiguring | offline | error
    utilization: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_used_mb: Mapped[int | None] = mapped_column(Integer, nullable=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    power_w: Mapped[float | None] = mapped_column(Float, nullable=True)
    processes: Mapped[list] = mapped_column(JSON, default=list)
    supported_profiles: Mapped[list] = mapped_column(JSON, default=list)
    reserved_for: Mapped[str] = mapped_column(String(20), default="any")
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class GpuAllocation(Base):
    """A reservation of a whole GPU or of one MIG instance. lock_key is unique among active rows, so two
    transactions can never hold the same device: the database itself refuses the second insert."""
    __tablename__ = "gpu_allocations"
    __table_args__ = (Index("uq_active_lock", "lock_key", unique=True,
                            sqlite_where=text("ended_at IS NULL AND lock_key IS NOT NULL"),
                            postgresql_where=text("ended_at IS NULL AND lock_key IS NOT NULL")),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    gpu_index: Mapped[int] = mapped_column(Integer)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"))
    job_kind: Mapped[str] = mapped_column(String(20))  # training | session | finetune | llm | inference
    job_id: Mapped[int] = mapped_column(Integer)
    session_id: Mapped[int | None] = mapped_column(ForeignKey("gpu_sessions.id", ondelete="SET NULL"), nullable=True, index=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("dgx_machines.id", ondelete="SET NULL"), nullable=True)
    gpu_device_id: Mapped[int | None] = mapped_column(ForeignKey("gpu_devices.id", ondelete="SET NULL"), nullable=True)
    mig_instance_id: Mapped[int | None] = mapped_column(ForeignKey("mig_instances.id", ondelete="SET NULL"), nullable=True)
    kind: Mapped[str] = mapped_column(String(20), default="exclusive")  # exclusive | mig | cpu
    lock_key: Mapped[str | None] = mapped_column(String(160), nullable=True)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


# ====================================================================== GPU orchestration
class RoleDef(Base):
    """Configurable permissions per role; rows override the defaults in security.PERMISSIONS."""
    __tablename__ = "roles"
    name: Mapped[str] = mapped_column(String(40), primary_key=True)
    label: Mapped[str] = mapped_column(String(80))
    permissions: Mapped[list] = mapped_column(JSON, default=list)
    priority: Mapped[int] = mapped_column(Integer, default=0)  # used by the priority scheduling policies


class Department(Base):
    __tablename__ = "departments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    name: Mapped[str] = mapped_column(String(200), unique=True)
    code: Mapped[str] = mapped_column(String(40), default="")


class DgxMachine(Base):
    __tablename__ = "dgx_machines"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    hostname: Mapped[str] = mapped_column(String(200), unique=True)
    model: Mapped[str] = mapped_column(String(120), default="")
    address: Mapped[str] = mapped_column(String(200), default="")  # where provisioned containers are reachable
    backend: Mapped[str] = mapped_column(String(20), default="docker")  # docker | kubernetes | simulation
    simulated: Mapped[bool] = mapped_column(Boolean, default=False)
    schedulable: Mapped[bool] = mapped_column(Boolean, default=True)  # admin drain switch
    status: Mapped[str] = mapped_column(String(20), default="online")  # online | offline | draining
    agent_token_hash: Mapped[str] = mapped_column(String(80), default="")
    agent_version: Mapped[str] = mapped_column(String(40), default="")
    info: Mapped[dict] = mapped_column(JSON, default=dict)  # driver, cuda, cpu, ram, containers, workloads
    last_heartbeat: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class MigProfile(Base):
    """Profiles a GPU model supports, as discovered through NVML. weight is the admin-defined share of a
    whole GPU used for metering (never derived from utilisation)."""
    __tablename__ = "mig_profiles"
    __table_args__ = (UniqueConstraint("gpu_model", "name"),)
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    gpu_model: Mapped[str] = mapped_column(String(120))
    name: Mapped[str] = mapped_column(String(40))  # e.g. 1g.23gb (as NVML reports it)
    profile_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    slices: Mapped[int] = mapped_column(Integer, default=1)
    memory_mb: Mapped[int] = mapped_column(Integer, default=0)
    max_instances: Mapped[int] = mapped_column(Integer, default=1)
    weight: Mapped[float] = mapped_column(Float, default=0.0)


class MigInstance(Base):
    __tablename__ = "mig_instances"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    gpu_device_id: Mapped[int] = mapped_column(ForeignKey("gpu_devices.id", ondelete="CASCADE"), index=True)
    uuid: Mapped[str] = mapped_column(String(80), index=True)
    profile: Mapped[str] = mapped_column(String(40))
    memory_mb: Mapped[int] = mapped_column(Integer, default=0)
    gi_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    ci_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    present: Mapped[bool] = mapped_column(Boolean, default=True)
    utilization: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_used_mb: Mapped[int | None] = mapped_column(Integer, nullable=True)
    last_seen: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Environment(Base):
    __tablename__ = "environments"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    key: Mapped[str] = mapped_column(String(60), unique=True)
    name: Mapped[str] = mapped_column(String(120))
    image: Mapped[str] = mapped_column(String(300))
    description: Mapped[str] = mapped_column(Text, default="")
    framework_version: Mapped[str] = mapped_column(String(80), default="")
    cuda_compat: Mapped[str] = mapped_column(String(80), default="")
    gpu_compat: Mapped[str] = mapped_column(String(200), default="")
    packages: Mapped[list] = mapped_column(JSON, default=list)
    storage_gb: Mapped[int] = mapped_column(Integer, default=50)
    jupyter: Mapped[dict] = mapped_column(JSON, default=dict)  # {"command": [...], "vscode": bool}
    limits: Mapped[dict] = mapped_column(JSON, default=dict)  # {"cpu": 16, "memory_gb": 128, "shm_gb": 16}
    workloads: Mapped[list] = mapped_column(JSON, default=list)
    custom: Mapped[bool] = mapped_column(Boolean, default=False)
    approved: Mapped[bool] = mapped_column(Boolean, default=True)
    enabled: Mapped[bool] = mapped_column(Boolean, default=True)
    created_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class FrameworkVersion(Base):
    __tablename__ = "framework_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    environment_id: Mapped[int] = mapped_column(ForeignKey("environments.id", ondelete="CASCADE"), index=True)
    framework: Mapped[str] = mapped_column(String(60))
    version: Mapped[str] = mapped_column(String(60))
    image_tag: Mapped[str] = mapped_column(String(120), default="")
    min_driver: Mapped[str] = mapped_column(String(40), default="")
    notes: Mapped[str] = mapped_column(Text, default="")


class GpuSession(Base):
    __tablename__ = "gpu_sessions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    code: Mapped[str] = mapped_column(String(40), unique=True)  # DSU-GPU-0001
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"), index=True)
    project_id: Mapped[int | None] = mapped_column(ForeignKey("projects.id", ondelete="SET NULL"), nullable=True)
    environment_id: Mapped[int] = mapped_column(ForeignKey("environments.id"))
    workload_type: Mapped[str] = mapped_column(String(60), default="Deep Learning")
    allocation_type: Mapped[str] = mapped_column(String(20))  # mig | exclusive | multi | distributed | cpu
    gpu_count: Mapped[int] = mapped_column(Integer, default=1)
    mig_profile: Mapped[str | None] = mapped_column(String(40), nullable=True)
    min_memory_gb: Mapped[float | None] = mapped_column(Float, nullable=True)
    request: Mapped[dict] = mapped_column(JSON, default=dict)
    status: Mapped[str] = mapped_column(String(20), default="pending", index=True)
    # pending | allocated | provisioning | running | stopping | stopped | failed | rejected
    message: Mapped[str] = mapped_column(Text, default="")
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("dgx_machines.id", ondelete="SET NULL"), nullable=True)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    idle_exempt: Mapped[bool] = mapped_column(Boolean, default=False)
    idle_since: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    idle_seconds: Mapped[float] = mapped_column(Float, default=0.0)
    idle_warned_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    stop_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    last_activity_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    stop_reason: Mapped[str] = mapped_column(String(60), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    ended_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)


class ContainerInstance(Base):
    __tablename__ = "container_instances"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int] = mapped_column(ForeignKey("gpu_sessions.id", ondelete="CASCADE"), index=True)
    machine_id: Mapped[int | None] = mapped_column(ForeignKey("dgx_machines.id", ondelete="SET NULL"), nullable=True, index=True)
    backend: Mapped[str] = mapped_column(String(20))
    desired: Mapped[str] = mapped_column(String(20), default="running")  # running | stopped
    state: Mapped[str] = mapped_column(String(20), default="requested")  # requested | starting | running | stopped | failed
    spec: Mapped[dict] = mapped_column(JSON, default=dict)
    external_id: Mapped[str] = mapped_column(String(200), default="")
    upstream: Mapped[str] = mapped_column(String(200), default="")  # host:port the proxy forwards to
    token: Mapped[str] = mapped_column(String(120), default="")
    signals: Mapped[dict] = mapped_column(JSON, default=dict)  # last activity report
    message: Mapped[str] = mapped_column(Text, default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class UsageRecord(Base):
    """Metering ledger. Denormalised and without cascading foreign keys so history survives deletions."""
    __tablename__ = "usage_records"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    session_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    session_code: Mapped[str] = mapped_column(String(40), default="")
    user_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    user_email: Mapped[str] = mapped_column(String(200), default="")
    role: Mapped[str] = mapped_column(String(40), default="")
    department: Mapped[str] = mapped_column(String(200), default="")
    project_id: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    project_name: Mapped[str] = mapped_column(String(200), default="")
    machine: Mapped[str] = mapped_column(String(200), default="")
    gpu_uuids: Mapped[list] = mapped_column(JSON, default=list)
    gpu_model: Mapped[str] = mapped_column(String(120), default="")
    allocation_type: Mapped[str] = mapped_column(String(20), default="")
    mig_profile: Mapped[str] = mapped_column(String(40), default="")
    environment: Mapped[str] = mapped_column(String(120), default="")
    gpu_count: Mapped[int] = mapped_column(Integer, default=0)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    ended_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    hours: Mapped[float] = mapped_column(Float, default=0.0)
    gpu_hours: Mapped[float] = mapped_column(Float, default=0.0)  # model A: count x hours (MIG: profile-hours)
    weighted_units: Mapped[float] = mapped_column(Float, default=0.0)  # model B: weight x hours
    idle_hours: Mapped[float] = mapped_column(Float, default=0.0)
    avg_gpu_util: Mapped[float | None] = mapped_column(Float, nullable=True)
    peak_memory_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    storage_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    cpu_ram: Mapped[dict] = mapped_column(JSON, default=dict)
    rate: Mapped[float] = mapped_column(Float, default=0.0)
    credits: Mapped[float] = mapped_column(Float, default=0.0)
    stop_reason: Mapped[str] = mapped_column(String(60), default="")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class GpuMetric(Base):
    __tablename__ = "gpu_metrics"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    machine_id: Mapped[int] = mapped_column(Integer, index=True)
    gpu_uuid: Mapped[str] = mapped_column(String(80), index=True)  # GPU or MIG device UUID
    time: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now, index=True)
    utilization: Mapped[float | None] = mapped_column(Float, nullable=True)
    memory_used_mb: Mapped[float | None] = mapped_column(Float, nullable=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    power_w: Mapped[float | None] = mapped_column(Float, nullable=True)
    sm_active: Mapped[float | None] = mapped_column(Float, nullable=True)
    processes: Mapped[int] = mapped_column(Integer, default=0)


class BillingRate(Base):
    __tablename__ = "billing_rates"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(20))  # exclusive | mig | cpu
    gpu_model: Mapped[str] = mapped_column(String(120), default="*")
    mig_profile: Mapped[str] = mapped_column(String(40), default="")
    role: Mapped[str] = mapped_column(String(40), default="*")
    credits_per_hour: Mapped[float] = mapped_column(Float, default=1.0)
    currency: Mapped[str] = mapped_column(String(20), default="credits")
    active: Mapped[bool] = mapped_column(Boolean, default=True)


class UserQuota(Base):
    __tablename__ = "user_quotas"
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), primary_key=True)
    max_active_sessions: Mapped[int] = mapped_column(Integer, default=1)
    max_gpus_per_session: Mapped[int] = mapped_column(Integer, default=1)
    max_session_hours: Mapped[float] = mapped_column(Float, default=8.0)
    allowed_allocations: Mapped[list] = mapped_column(JSON, default=lambda: ["mig", "exclusive", "cpu"])
    monthly_gpu_hours: Mapped[float | None] = mapped_column(Float, nullable=True)
    granted_by: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class Notification(Base):
    __tablename__ = "notifications"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id", ondelete="CASCADE"), index=True)
    kind: Mapped[str] = mapped_column(String(40))  # idle_warning | shutdown | released | expiry_warning | info
    title: Mapped[str] = mapped_column(String(200))
    body: Mapped[str] = mapped_column(Text, default="")
    session_id: Mapped[int | None] = mapped_column(Integer, nullable=True)
    read: Mapped[bool] = mapped_column(Boolean, default=False)
    delivered: Mapped[dict] = mapped_column(JSON, default=dict)  # channel -> time
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class InferenceJob(Base):
    """A job registered from inside a GPU session (training or inference). While it is active the idle
    engine never stops the session, whatever the GPU utilisation."""
    __tablename__ = "inference_jobs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    kind: Mapped[str] = mapped_column(String(20), default="inference")  # inference | training
    user_id: Mapped[int] = mapped_column(ForeignKey("users.id"))
    session_id: Mapped[int | None] = mapped_column(ForeignKey("gpu_sessions.id", ondelete="SET NULL"), nullable=True, index=True)
    name: Mapped[str] = mapped_column(String(200))
    status: Mapped[str] = mapped_column(String(20), default="running")
    last_request_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class OrchSetting(Base):
    __tablename__ = "orch_settings"
    key: Mapped[str] = mapped_column(String(60), primary_key=True)
    value: Mapped[dict] = mapped_column(JSON, default=dict)


class ServiceStatus(Base):
    __tablename__ = "service_status"
    name: Mapped[str] = mapped_column(String(60), primary_key=True)
    host: Mapped[str] = mapped_column(String(200), default="")
    ok: Mapped[bool] = mapped_column(Boolean, default=True)
    detail: Mapped[dict] = mapped_column(JSON, default=dict)
    beat_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)


class MigConfigRequest(Base):
    """Admin-controlled MIG layout change, carried out by the node agent only while the GPU holds no allocation."""
    __tablename__ = "mig_config_requests"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    gpu_device_id: Mapped[int] = mapped_column(ForeignKey("gpu_devices.id", ondelete="CASCADE"))
    action: Mapped[str] = mapped_column(String(20))  # enable | disable | layout
    layout: Mapped[list] = mapped_column(JSON, default=list)  # profile names
    status: Mapped[str] = mapped_column(String(20), default="pending")  # pending | applying | done | failed
    message: Mapped[str] = mapped_column(Text, default="")
    requested_by: Mapped[int] = mapped_column(ForeignKey("users.id"))
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=now)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
