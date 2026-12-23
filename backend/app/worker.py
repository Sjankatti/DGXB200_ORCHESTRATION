"""Training worker.

    python -m app.worker            # scheduler loop: one job per GPU, isolated subprocesses
    python -m app.worker run <id>   # (internal) run one job; CUDA_VISIBLE_DEVICES is set by the scheduler

The scheduler respects each user's concurrent-job limit and GPU-hour quota, keeps one job per GPU,
writes the GPU/software report the API shows, records GPU hours and registers finished models.
"""
import os
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import func, select
from sqlalchemy.exc import IntegrityError

from .config import settings
from .db import SessionLocal
from .models import (GpuAllocation, JobMetric, JobStatus, ModelVersion, RegisteredModel, TrainingJob, User,
                     DatasetVersion)
from .services import gpu as gpusvc


def utcnow():
    return datetime.now(timezone.utc)


# ================================================================== one job (child process)
class TrainContext:
    def __init__(self, db, job: TrainingJob, device: str):
        self.db, self.job, self.device = db, job, device
        self.task, self.arch = job.task.value, job.architecture
        self.out_dir = Path(settings.storage_dir) / "checkpoints" / f"job_{job.id}"
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.epochs = int(job.hyperparams.get("epochs", 1))
        self._last_cancel_check = 0.0

    def log(self, msg: str):
        self.job.message = (self.job.message + "\n" + msg).strip()[-4000:]
        self.db.commit()

    def check_cancel(self):
        if time.time() - self._last_cancel_check < 2:
            return
        self._last_cancel_check = time.time()
        self.db.refresh(self.job, ["cancel_requested"])
        if self.job.cancel_requested:
            from .ml.trainers import Cancelled
            raise Cancelled()

    def gpu_sample(self) -> dict:
        if not self.device.startswith("cuda"):
            return {}
        try:
            import pynvml
            import torch
            pynvml.nvmlInit()
            idx = int(os.environ.get("AIF_PHYSICAL_GPU", "0"))
            h = pynvml.nvmlDeviceGetHandleByIndex(idx)
            util = pynvml.nvmlDeviceGetUtilizationRates(h).gpu
            mem = torch.cuda.max_memory_allocated() / 2**20
            return {"gpu_util": float(util), "gpu_mem_mb": float(mem)}
        except Exception:
            return {}

    def report(self, epoch, seconds=0.0, **m):
        self.db.add(JobMetric(job_id=self.job.id, epoch=epoch, seconds=seconds,
                              **{k: (None if v is None else float(v)) for k, v in m.items()}))
        self.job.progress = min(1.0, epoch / max(1, self.epochs))
        self.db.commit()
        if self.job.mlflow_run_id:
            try:
                import mlflow
                mlflow.log_metrics({k: float(v) for k, v in m.items() if v is not None}, step=epoch)
            except Exception:
                pass


def run_job(job_id: int):
    from .ml import trainers
    db = SessionLocal()
    job = db.get(TrainingJob, job_id)
    version = db.get(DatasetVersion, job.dataset_version_id)
    device = "cpu"
    try:
        import torch
        if torch.cuda.is_available() and job.gpu_index is not None:
            device = "cuda:0"  # the scheduler exposes exactly one GPU
            torch.backends.cudnn.benchmark = True
            job.device = f"GPU {job.gpu_index}: {torch.cuda.get_device_name(0)}"
        else:
            job.device = "CPU"
    except ImportError:
        job.device = "CPU (scikit-learn only)"
    db.commit()
    ctx = TrainContext(db, job, device)
    hp = dict(job.hyperparams)
    if settings.mlflow_tracking_uri:
        try:
            import mlflow
            mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
            mlflow.set_experiment(f"project-{job.project_id}")
            run = mlflow.start_run(run_name=f"job-{job.id}-{job.name}")
            mlflow.log_params({k: v for k, v in hp.items() if isinstance(v, (int, float, str, bool))} | {"architecture": job.architecture})
            job.mlflow_run_id = run.info.run_id
            db.commit()
        except Exception as e:
            ctx.log(f"MLflow logging disabled: {e}")
    try:
        res = trainers.run(ctx, version, hp)
        job.final_metrics = {k: v for k, v in (res.get("final") or {}).items()}
        job.checkpoint_path = res["checkpoint"]
        job.status = JobStatus.succeeded
        job.progress = 1.0
        register_model(db, job, res)
        ctx.log("Training finished. Model registered.")
    except trainers.Cancelled:
        job.status = JobStatus.cancelled
        ctx.log("Cancelled by user.")
    except Exception as e:
        job.status = JobStatus.failed
        ctx.log(f"Failed: {e}")
        print(traceback.format_exc(), file=sys.stderr)
    finally:
        job.finished_at = utcnow()
        db.commit()
        if job.mlflow_run_id:
            try:
                import mlflow
                mlflow.end_run(status="FINISHED" if job.status == JobStatus.succeeded else "FAILED")
            except Exception:
                pass
        db.close()


# ================================================================== pipeline jobs (child process)
def run_pipeline(kind: str, pid: int):
    """ONNX export (CPU is enough) or TensorRT engine build (needs a GPU), logged on the row itself."""
    from .models import OnnxExport, TensorRTEngine
    db = SessionLocal()
    row = db.get(OnnxExport if kind == "onnx" else TensorRTEngine, pid)

    def log(msg):
        row.log = (row.log + "\n" + str(msg)).strip()[-8000:]
        db.commit()
    try:
        if kind == "onnx":
            from .pipeline import onnx_export
            v = db.get(ModelVersion, row.model_version_id)
            job = db.get(TrainingJob, v.training_job_id) if v.training_job_id else None
            ds = db.get(DatasetVersion, job.dataset_version_id) if job else None
            r = onnx_export.export(v, ds.path if ds else None, row.opset, log)
            row.path, row.valid, row.max_abs_diff, row.label_agreement = r["path"], r["valid"], r["max_abs_diff"], r["label_agreement"]
            row.graph, row.ort_ms, row.size_bytes = r["graph"], r["ort_ms"], Path(r["path"]).stat().st_size
            row.input_shape = r["graph"]["inputs"][0]["dims"] if r["graph"]["inputs"] else []
        else:
            from .models import OnnxExport as _O
            from .pipeline import tensorrt_build
            exp = db.get(_O, row.onnx_export_id)
            r = tensorrt_build.build(exp.path, row.id, row.precision, row.max_batch, log=log)
            row.path, row.gpu_name, row.trt_version = r["path"], r["gpu_name"], r["trt_version"]
            row.profile, row.benchmark = r["profile"], r["benchmark"]
        row.status = JobStatus.succeeded
    except Exception as e:
        row.status = JobStatus.failed
        log(f"Failed: {e}")
        print(traceback.format_exc(), file=sys.stderr)
    finally:
        row.finished_at = utcnow()
        db.commit()
        db.close()


def register_model(db, job: TrainingJob, res: dict):
    name = job.name
    m = db.scalar(select(RegisteredModel).where(RegisteredModel.project_id == job.project_id, RegisteredModel.name == name))
    if not m:
        m = RegisteredModel(project_id=job.project_id, name=name, task=job.task, architecture=job.architecture, owner_id=job.user_id)
        db.add(m)
        db.flush()
    n = (db.scalar(select(func.max(ModelVersion.version)).where(ModelVersion.model_id == m.id)) or 0) + 1
    p = Path(res["checkpoint"])
    db.add(ModelVersion(model_id=m.id, version=n, training_job_id=job.id, framework_format=res["framework"], path=str(p),
                        size_bytes=p.stat().st_size if p.exists() else 0, metrics=job.final_metrics, io_spec=res.get("io", {})))
    db.commit()


# ================================================================== scheduler (parent process)
def _gpu_lock_key(db, index: int):
    from .models import DgxMachine, GpuDevice
    host = os.environ.get("AIF_MACHINE_HOSTNAME") or __import__("socket").gethostname()
    g = db.scalar(select(GpuDevice).join(DgxMachine, DgxMachine.id == GpuDevice.machine_id)
                  .where(DgxMachine.hostname == host, GpuDevice.index == index))
    return f"gpu:{g.uuid}" if g and g.uuid and not g.mig_enabled else None


def _child_limits():
    """Runs in each training child before exec: lower priority, no core dumps, bounded file handles."""
    import resource
    os.nice(5)
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_NOFILE, (8192, 8192))

class Scheduler:
    def __init__(self):
        self.running: dict[int, tuple[subprocess.Popen, int | None, float]] = {}  # job id -> (proc, gpu, start)
        self.pipes: dict[tuple[str, int], tuple[subprocess.Popen, int | None, float]] = {}  # (onnx|trt, id) -> ...
        self.stop = False
        self.last_report = 0.0

    def gpus(self) -> list[int]:
        return [g["index"] for g in (gpusvc.nvml_status() or gpusvc.smi_status())]

    def tick(self):
        now = time.time()
        if now - self.last_report > 5:
            gpusvc.write_report()
            self.last_report = now
        self.reap()
        db = SessionLocal()
        try:
            busy = {g for (_, g, _) in self.running.values() if g is not None}
            free = [g for g in self.gpus() if g not in busy]
            cpu_slots = int(os.environ.get("AIF_CPU_SLOTS", "2")) - sum(1 for (_, g, _) in self.running.values() if g is None)
            queued = db.scalars(select(TrainingJob).where(TrainingJob.status == JobStatus.queued).order_by(TrainingJob.id)).all()
            for job in queued:
                if job.cancel_requested:
                    job.status, job.finished_at = JobStatus.cancelled, utcnow()
                    continue
                user = db.get(User, job.user_id)
                mine = sum(1 for jid in self.running if db.get(TrainingJob, jid).user_id == user.id)
                if mine >= user.max_concurrent_jobs:
                    continue
                want = job.gpu_index
                if want is not None:
                    if user.gpu_hours_used >= user.gpu_quota_hours:
                        job.status, job.finished_at = JobStatus.failed, utcnow()
                        job.message = "GPU-hour quota used up. Ask an administrator for more."
                        continue
                    if want not in free:
                        if want not in self.gpus():
                            job.message = f"GPU {want} is not present on this server; waiting." if want not in busy else job.message
                        continue
                    free.remove(want)
                elif cpu_slots <= 0:
                    continue
                else:
                    cpu_slots -= 1
                self.launch(db, job)
            db.commit()
            self.pipeline_tick(db, free, cpu_slots)
        finally:
            db.close()

    def pipeline_tick(self, db, free: list[int], cpu_slots: int):
        from .models import OnnxExport, TensorRTEngine
        busy = {g for (_, g, _) in self.pipes.values() if g is not None}
        free = [g for g in free if g not in busy]
        cpu_slots -= sum(1 for (_, g, _) in self.pipes.values() if g is None)
        for row in db.scalars(select(OnnxExport).where(OnnxExport.status == JobStatus.queued).order_by(OnnxExport.id)).all():
            if cpu_slots <= 0:
                break
            cpu_slots -= 1
            self.launch_pipe(db, "onnx", row, None)
        for row in db.scalars(select(TensorRTEngine).where(TensorRTEngine.status == JobStatus.queued).order_by(TensorRTEngine.id)).all():
            if not self.gpus():
                row.status, row.finished_at = JobStatus.failed, utcnow()
                row.log = (row.log + "\nTensorRT engines are built on an NVIDIA GPU, and no GPU is visible to this worker. "
                           "Run this step on a DGX B200; the demo server has no GPU.").strip()
                continue
            want = row.gpu_index if row.gpu_index is not None else (free[0] if free else None)
            if want is None or want not in free:
                continue
            free.remove(want)
            row.gpu_index = want
            self.launch_pipe(db, "trt", row, want)
        db.commit()

    def launch_pipe(self, db, kind: str, row, gpu: int | None):
        env = {k: v for k, v in os.environ.items() if k not in ("AIF_JWT_SECRET", "AIF_ADMIN_PASSWORD")}
        env["CUDA_VISIBLE_DEVICES"] = "" if gpu is None else str(gpu)
        if gpu is not None:
            db.add(GpuAllocation(gpu_index=gpu, user_id=row.user_id, job_kind="tensorrt", job_id=row.id, kind="exclusive",
                                 lock_key=_gpu_lock_key(db, gpu)))
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                return
        row.status = JobStatus.running
        db.commit()
        log = open(Path(settings.storage_dir) / "checkpoints" / f"{kind}_{row.id}.log", "w")
        p = subprocess.Popen([sys.executable, "-m", "app.worker", "pipe", kind, str(row.id)], env=env, stdout=log,
                             stderr=subprocess.STDOUT, preexec_fn=_child_limits, start_new_session=True)
        self.pipes[(kind, row.id)] = (p, gpu, time.time())

    def reap_pipes(self):
        from .models import OnnxExport, TensorRTEngine
        for (kind, rid), (p, g, t0) in list(self.pipes.items()):
            if p.poll() is None:
                continue
            del self.pipes[(kind, rid)]
            db = SessionLocal()
            try:
                row = db.get(OnnxExport if kind == "onnx" else TensorRTEngine, rid)
                if row and row.status == JobStatus.running:
                    row.status, row.finished_at = JobStatus.failed, utcnow()
                    row.log = (row.log + f"\nWorker process exited with code {p.returncode}.").strip()
                if g is not None:
                    a = db.scalar(select(GpuAllocation).where(GpuAllocation.job_id == rid, GpuAllocation.job_kind == "tensorrt",
                                                              GpuAllocation.ended_at.is_(None)))
                    if a:
                        a.ended_at = utcnow()
                db.commit()
            finally:
                db.close()

    def launch(self, db, job: TrainingJob):
        # The child gets no web secrets: it only needs the database URL and storage path.
        env = {k: v for k, v in os.environ.items() if k not in ("AIF_JWT_SECRET", "AIF_ADMIN_PASSWORD")}
        if job.gpu_index is None:
            env["CUDA_VISIBLE_DEVICES"] = ""
        else:
            env["CUDA_VISIBLE_DEVICES"] = str(job.gpu_index)
            env["AIF_PHYSICAL_GPU"] = str(job.gpu_index)
            # Share the orchestrator's device registry: if this worker's machine is a registered DGX, the GPU is
            # locked like any GPU session, so a training job and a session can never hold the same GPU.
            lock = _gpu_lock_key(db, job.gpu_index)
            db.add(GpuAllocation(gpu_index=job.gpu_index, user_id=job.user_id, job_kind="training", job_id=job.id,
                                 kind="exclusive", lock_key=lock))
            try:
                db.flush()
            except IntegrityError:
                db.rollback()
                job.message = f"GPU {job.gpu_index} is allocated to a GPU session; waiting."
                db.commit()
                return
        job.status, job.started_at = JobStatus.running, utcnow()
        db.commit()
        log = open(Path(settings.storage_dir) / "checkpoints" / f"job_{job.id}.log", "w")
        p = subprocess.Popen([sys.executable, "-m", "app.worker", "run", str(job.id)], env=env, stdout=log, stderr=subprocess.STDOUT,
                             preexec_fn=_child_limits, start_new_session=True)
        self.running[job.id] = (p, job.gpu_index, time.time())

    def enforce_limits(self):
        """Stop jobs that run past AIF_MAX_JOB_HOURS or past the owner's GPU-hour quota."""
        max_h = float(os.environ.get("AIF_MAX_JOB_HOURS", "72"))
        for jid, (p, g, t0) in list(self.running.items()):
            if p.poll() is not None:
                continue
            hours = (time.time() - t0) / 3600
            db = SessionLocal()
            try:
                job = db.get(TrainingJob, jid)
                u = db.get(User, job.user_id)
                why = None
                if hours > max_h:
                    why = f"Stopped: ran longer than the {max_h:g}-hour limit per job."
                elif g is not None and (u.gpu_hours_used or 0) + hours > u.gpu_quota_hours:
                    why = "Stopped: GPU-hour quota used up during this job."
                if why:
                    try:
                        os.killpg(p.pid, signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                    job.message = (job.message + "\n" + why).strip()
                    db.commit()
            finally:
                db.close()

    def reap(self):
        self.enforce_limits()
        self.reap_pipes()
        for jid, (p, g, t0) in list(self.running.items()):
            if p.poll() is None:
                continue
            del self.running[jid]
            db = SessionLocal()
            try:
                job = db.get(TrainingJob, jid)
                if job.status == JobStatus.running:  # child died without reporting
                    job.status, job.finished_at = JobStatus.failed, utcnow()
                    job.message = (job.message + f"\nWorker process exited with code {p.returncode}.").strip()
                if g is not None:
                    hours = (time.time() - t0) / 3600
                    u = db.get(User, job.user_id)
                    u.gpu_hours_used = (u.gpu_hours_used or 0) + hours
                    a = db.scalar(select(GpuAllocation).where(GpuAllocation.job_id == jid, GpuAllocation.job_kind == "training",
                                                              GpuAllocation.ended_at.is_(None)))
                    if a:
                        a.ended_at = utcnow()
                db.commit()
            finally:
                db.close()

    def loop(self):
        (Path(settings.storage_dir) / "checkpoints").mkdir(parents=True, exist_ok=True)
        self.recover()
        signal.signal(signal.SIGTERM, lambda *_: setattr(self, "stop", True))
        print("AI Factory worker started; GPUs:", self.gpus() or "none (CPU mode)", flush=True)
        while not self.stop:
            try:
                self.tick()
            except Exception:
                traceback.print_exc()
            time.sleep(settings.worker_poll_seconds)

    def recover(self):
        """Jobs left 'running' by a previous worker crash are marked failed."""
        db = SessionLocal()
        for j in db.scalars(select(TrainingJob).where(TrainingJob.status == JobStatus.running)):
            j.status, j.finished_at = JobStatus.failed, utcnow()
            j.message = (j.message + "\nInterrupted: the worker restarted.").strip()
        from .models import OnnxExport, TensorRTEngine
        for M in (OnnxExport, TensorRTEngine):
            for r in db.scalars(select(M).where(M.status == JobStatus.running)):
                r.status, r.finished_at = JobStatus.failed, utcnow()
                r.log = (r.log + "\nInterrupted: the worker restarted.").strip()
        try:
            from .models import OrchSetting
            from .pipeline import tensorrt_build
            caps = tensorrt_build.available() | {"gpus": self.gpus()}
            row = db.get(OrchSetting, "worker_caps") or OrchSetting(key="worker_caps")
            row.value = caps
            db.merge(row)
        except Exception:
            traceback.print_exc()
        db.commit()
        db.close()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "run":
        run_job(int(sys.argv[2]))
    elif len(sys.argv) == 4 and sys.argv[1] == "pipe":
        run_pipeline(sys.argv[2], int(sys.argv[3]))
    else:
        Scheduler().loop()
