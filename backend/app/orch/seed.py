"""First-run data: roles, environment registry, billing rates. Idempotent: existing rows are left alone."""
import os

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import BillingRate, Environment, FrameworkVersion, Role, RoleDef
from ..security import PERMISSIONS, ROLE_PRIORITY, set_role_overrides

ROLE_LABELS = {"super_admin": "Super Administrator", "factory_admin": "AI Factory Administrator", "faculty": "Faculty",
               "research_scholar": "Research Scholar", "student": "Student", "developer": "Developer",
               "industry_partner": "Industry Partner", "guest": "Guest User"}

NGC = os.environ.get("AIF_NGC_TAG", "26.11")
JUPYTER = {"port": 8888, "vscode": False}
BASE_LIMITS = {"cpu": 16, "memory_gb": 128, "shm_gb": 16}

# Image tags are defaults: an administrator confirms each one against NGC (or their own registry) and can edit it.
ENVIRONMENTS = [
    dict(key="pytorch", name="PyTorch", image=f"nvcr.io/nvidia/pytorch:{NGC}-py3",
         description="NGC PyTorch: CUDA, cuDNN, NCCL, PyTorch, torchvision, torchaudio, JupyterLab and the SciPy stack.",
         framework_version=f"NGC PyTorch {NGC}", cuda_compat="CUDA as shipped in the NGC release",
         gpu_compat="Blackwell, Hopper, Ampere",
         packages=["CUDA", "cuDNN", "PyTorch", "Torchvision", "Torchaudio", "JupyterLab", "NumPy", "Pandas", "Scikit-learn", "Matplotlib"],
         workloads=["Machine Learning", "Deep Learning", "Computer Vision", "NLP", "Scientific Computing"]),
    dict(key="pytorch-vscode", name="PyTorch + VS Code", image=f"aif/pytorch-vscode:{NGC}",
         description="The PyTorch environment with code-server behind JupyterLab (build deploy/images/pytorch-vscode).",
         framework_version=f"NGC PyTorch {NGC}", cuda_compat="as NGC PyTorch", gpu_compat="Blackwell, Hopper, Ampere",
         packages=["PyTorch", "JupyterLab", "code-server", "jupyter-vscode-proxy"], jupyter={"port": 8888, "vscode": True},
         workloads=["Deep Learning", "CUDA Development", "NLP"]),
    dict(key="tensorflow", name="TensorFlow", image="nvcr.io/nvidia/tensorflow:25.02-tf2-py3",
         description="NGC TensorFlow 2 with Keras and JupyterLab. NGC's last TensorFlow release; check its driver support on your DGX.",
         framework_version="NGC TensorFlow 25.02", cuda_compat="CUDA 12.8", gpu_compat="Hopper, Ampere (check Blackwell support)",
         packages=["TensorFlow", "Keras", "JupyterLab", "NumPy", "Pandas"], workloads=["Deep Learning", "Computer Vision"]),
    dict(key="rapids", name="RAPIDS", image="nvcr.io/nvidia/rapidsai/notebooks:25.10-cuda12-py3.12",
         description="cuDF, cuML, cuGraph and RMM with JupyterLab.", framework_version="RAPIDS 25.10", cuda_compat="CUDA 12",
         gpu_compat="Blackwell, Hopper, Ampere", packages=["cuDF", "cuML", "cuGraph", "RMM", "JupyterLab"],
         workloads=["Machine Learning", "Scientific Computing"]),
    dict(key="cv", name="Computer Vision", image=f"aif/cv:{NGC}",
         description="PyTorch with OpenCV, Ultralytics YOLO, ONNX and TensorRT (build deploy/images/cv).",
         framework_version=f"NGC PyTorch {NGC}", cuda_compat="as NGC PyTorch", gpu_compat="Blackwell, Hopper, Ampere",
         packages=["PyTorch", "OpenCV", "Ultralytics YOLO", "Torchvision", "ONNX", "TensorRT"], workloads=["Computer Vision"]),
    dict(key="genai", name="Generative AI", image=f"aif/genai:{NGC}",
         description="Transformers, Datasets, Accelerate, PEFT, TRL, bitsandbytes and vLLM (build deploy/images/genai).",
         framework_version=f"NGC PyTorch {NGC}", cuda_compat="as NGC PyTorch", gpu_compat="Blackwell, Hopper",
         packages=["Transformers", "Datasets", "Accelerate", "PEFT", "TRL", "bitsandbytes", "vLLM"],
         workloads=["Generative AI", "LLM Fine-Tuning", "LLM Inference", "NLP"]),
    dict(key="nemo", name="NVIDIA NeMo", image="nvcr.io/nvidia/nemo:25.09",
         description="NeMo Framework with Megatron Core and JupyterLab.", framework_version="NeMo 25.09", cuda_compat="as NGC",
         gpu_compat="Blackwell, Hopper, Ampere", packages=["NeMo Framework", "NeMo Toolkit", "Megatron Core", "JupyterLab"],
         workloads=["Generative AI", "LLM Fine-Tuning", "NLP"]),
    dict(key="cuda-dev", name="CUDA Development", image="nvcr.io/nvidia/cuda:13.0.1-devel-ubuntu24.04",
         description="CUDA Toolkit, compilers, Nsight Systems; JupyterLab is added at start (pip, user site).",
         framework_version="CUDA 13.0", cuda_compat="CUDA 13.0 (driver R580+)", gpu_compat="Blackwell, Hopper, Ampere",
         packages=["CUDA Toolkit", "CUDA Samples (clone)", "Nsight Systems", "gcc/g++"], workloads=["CUDA Development", "Scientific Computing"],
         jupyter={"port": 8888, "vscode": False, "install": True}),
    dict(key="trt-triton", name="TensorRT and Triton", image=f"nvcr.io/nvidia/tritonserver:{NGC}-py3",
         description="Triton Inference Server with TensorRT, ONNX and ONNX Runtime, plus model repository templates.",
         framework_version=f"Triton {NGC}", cuda_compat="as NGC", gpu_compat="Blackwell, Hopper, Ampere",
         packages=["TensorRT", "ONNX", "ONNX Runtime", "Triton Inference Server", "Model repository templates"],
         workloads=["TensorRT Optimization", "Triton Model Serving", "LLM Inference"], jupyter={"port": 8888, "vscode": False, "install": True}),
    dict(key="tao", name="NVIDIA TAO", image="nvcr.io/nvidia/tao/tao-toolkit:6.0.0-pyt",
         description="TAO Toolkit container. Accept the TAO licence on NGC before use.", framework_version="TAO 6",
         cuda_compat="as NGC", gpu_compat="Hopper, Ampere (check Blackwell support)", packages=["TAO Toolkit"],
         workloads=["Computer Vision"], jupyter={"port": 8888, "vscode": False, "install": True}),
]

RATES = [("exclusive", "*", "", 1.0), ("cpu", "*", "", 0.05)]  # MIG rates follow profile weights unless set


def seed(db: Session):
    for name, perms in PERMISSIONS.items():
        if not db.get(RoleDef, name.value):
            db.add(RoleDef(name=name.value, label=ROLE_LABELS[name.value], permissions=sorted(perms),
                           priority=ROLE_PRIORITY.get(name, 0)))
    for e in ENVIRONMENTS:
        if not db.scalar(select(Environment).where(Environment.key == e["key"])):
            data = {**e}
            data.setdefault("jupyter", JUPYTER)
            data.setdefault("limits", BASE_LIMITS)
            env = Environment(**data)
            db.add(env)
            db.flush()
            db.add(FrameworkVersion(environment_id=env.id, framework=e["name"], version=e["framework_version"],
                                    image_tag=e["image"].split(":")[-1], notes="Default tag; confirm on NGC."))
    if not db.scalar(select(BillingRate)):
        for kind, model, prof, rate in RATES:
            db.add(BillingRate(kind=kind, gpu_model=model, mig_profile=prof, credits_per_hour=rate))
    db.commit()
    load_roles(db)


def load_roles(db: Session):
    rows = db.scalars(select(RoleDef)).all()
    set_role_overrides({r.name: r.permissions for r in rows})
