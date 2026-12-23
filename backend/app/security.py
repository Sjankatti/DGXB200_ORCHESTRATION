import hashlib
import secrets
from datetime import datetime, timedelta, timezone

import bcrypt
import jwt

from .config import settings
from .models import Role

ALGO = "HS256"


def hash_password(p: str) -> str:
    return bcrypt.hashpw(p.encode(), bcrypt.gensalt()).decode()


def verify_password(p: str, h: str) -> bool:
    try:
        return bcrypt.checkpw(p.encode(), h.encode())
    except ValueError:
        return False


def make_token(user_id: int, role: str) -> str:
    exp = datetime.now(timezone.utc) + timedelta(minutes=settings.jwt_minutes)
    return jwt.encode({"sub": str(user_id), "role": role, "exp": exp}, settings.jwt_secret, algorithm=ALGO)


def read_token(token: str) -> dict:
    return jwt.decode(token, settings.jwt_secret, algorithms=[ALGO])


def new_api_key() -> tuple[str, str, str]:
    """Returns (full key shown once, prefix stored, sha256 hash stored)."""
    raw = "aif_" + secrets.token_urlsafe(32)
    return raw, raw[:12], hashlib.sha256(raw.encode()).hexdigest()


def hash_api_key(raw: str) -> str:
    return hashlib.sha256(raw.encode()).hexdigest()


# Role-based permissions. These are the defaults; the roles table (editable by a Super Administrator)
# overrides them at run time through set_role_overrides().
GPU_USER = {"gpu.request", "sessions.own", "usage.own"}
PERMISSIONS: dict[Role, set[str]] = {
    Role.super_admin: {"*"},
    Role.factory_admin: {"users.manage", "users.view", "projects.all", "datasets.all", "training.all", "gpu.manage",
                         "audit.view", "training.run", "datasets.write", "projects.create", "sessions.all", "usage.all",
                         "infra.manage", "quotas.manage", "environments.manage", "policies.manage"} | GPU_USER,
    Role.faculty: {"projects.create", "datasets.write", "training.run", "users.view", "usage.project", "quotas.allocate"} | GPU_USER,
    Role.research_scholar: {"projects.create", "datasets.write", "training.run"} | GPU_USER,
    Role.developer: {"projects.create", "datasets.write", "training.run", "apikeys.create"} | GPU_USER,
    Role.student: {"projects.create", "datasets.write", "training.run"} | GPU_USER,
    Role.industry_partner: {"projects.create", "datasets.write", "training.run", "apikeys.create"} | GPU_USER,
    Role.guest: {"usage.own"},
}
ROLE_PRIORITY = {Role.super_admin: 100, Role.factory_admin: 90, Role.faculty: 70, Role.research_scholar: 60,
                 Role.industry_partner: 55, Role.developer: 50, Role.student: 40, Role.guest: 0}

DEFAULT_QUOTAS = {  # gpu hours, concurrent jobs, storage MB
    Role.super_admin: (1e6, 16, 1_000_000), Role.factory_admin: (1e6, 16, 1_000_000),
    Role.faculty: (200, 4, 100_000), Role.research_scholar: (100, 2, 50_000),
    Role.developer: (50, 2, 20_000), Role.student: (10, 1, 2_048),
    Role.industry_partner: (50, 2, 50_000), Role.guest: (0, 0, 512),
}
# Defaults for GPU sessions: (max active sessions, max GPUs per session, max session hours, allowed allocation kinds)
DEFAULT_SESSION_QUOTAS = {
    Role.super_admin: (16, 8, 168, ["mig", "exclusive", "multi", "distributed", "cpu"]),
    Role.factory_admin: (16, 8, 168, ["mig", "exclusive", "multi", "distributed", "cpu"]),
    Role.faculty: (4, 4, 72, ["mig", "exclusive", "multi", "distributed", "cpu"]),
    Role.research_scholar: (2, 2, 48, ["mig", "exclusive", "multi", "cpu"]),
    Role.industry_partner: (2, 2, 48, ["mig", "exclusive", "multi", "cpu"]),
    Role.developer: (2, 1, 24, ["mig", "exclusive", "cpu"]),
    Role.student: (1, 1, 8, ["mig", "exclusive", "cpu"]),
    Role.guest: (0, 0, 0, []),
}

_OVERRIDES: dict[str, set[str]] = {}


def set_role_overrides(rows: dict[str, list[str]]):
    _OVERRIDES.clear()
    _OVERRIDES.update({k: set(v) for k, v in rows.items()})


def permissions_for(role) -> set[str]:
    name = role.value if isinstance(role, Role) else str(role)
    if name in _OVERRIDES:
        return _OVERRIDES[name]
    try:
        return PERMISSIONS.get(Role(name), set())
    except ValueError:
        return set()


def can(role, perm: str) -> bool:
    p = permissions_for(role)
    return "*" in p or perm in p
