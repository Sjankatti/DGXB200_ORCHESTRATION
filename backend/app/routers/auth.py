from datetime import datetime, timezone

from fastapi import APIRouter, Depends, HTTPException, Request, Response
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from ..audit import audit
from ..config import settings
from ..db import get_db
from ..deps import current_user
from ..models import Role, User
from ..schemas import LoginIn, RegisterIn, TokenOut, UserOut
from ..security import DEFAULT_QUOTAS, hash_password, make_token, verify_password

router = APIRouter(prefix="/api/auth", tags=["auth"])
COOKIE = "aif_token"


def set_session_cookie(response: Response, token: str):
    """HttpOnly cookie used only by the /session/ proxy (JupyterLab links); the API itself takes the Bearer token."""
    response.set_cookie(COOKIE, token, httponly=True, samesite="lax", secure=settings.cookie_secure, path="/",
                        max_age=settings.jwt_minutes * 60)


@router.post("/register", response_model=TokenOut, status_code=201)
def register(body: RegisterIn, request: Request, response: Response, db: Session = Depends(get_db)):
    if not settings.allow_self_registration:
        raise HTTPException(403, "Self-registration is closed. Ask an administrator for an account.")
    if db.scalar(select(func.count()).select_from(User).where(func.lower(User.email) == body.email.lower())):
        raise HTTPException(409, "An account with this email already exists.")
    gq, cj, sq = DEFAULT_QUOTAS[Role.student]
    u = User(email=body.email.lower(), full_name=body.full_name.strip(), department=body.department.strip(),
             password_hash=hash_password(body.password), role=Role.student, gpu_quota_hours=gq,
             max_concurrent_jobs=cj, storage_quota_mb=sq, last_login_at=datetime.now(timezone.utc))
    db.add(u)
    db.commit()
    audit(db, request, u.id, "user.register", "user", u.id)
    tok = make_token(u.id, u.role.value)
    set_session_cookie(response, tok)
    return TokenOut(access_token=tok, user=UserOut.model_validate(u))


@router.post("/login", response_model=TokenOut)
def login(body: LoginIn, request: Request, response: Response, db: Session = Depends(get_db)):
    u = db.scalar(select(User).where(func.lower(User.email) == body.email.lower()))
    if not u or not verify_password(body.password, u.password_hash):
        audit(db, request, u.id if u else None, "user.login_failed", "user", u.id if u else "", email=body.email.lower())
        raise HTTPException(401, "Wrong email or password.")
    if not u.is_active:
        raise HTTPException(403, "This account is disabled.")
    u.last_login_at = datetime.now(timezone.utc)
    db.commit()
    audit(db, request, u.id, "user.login", "user", u.id)
    tok = make_token(u.id, u.role.value)
    set_session_cookie(response, tok)
    return TokenOut(access_token=tok, user=UserOut.model_validate(u))


@router.post("/logout")
def logout(request: Request, response: Response, user: User = Depends(current_user), db: Session = Depends(get_db)):
    audit(db, request, user.id, "user.logout", "user", user.id)
    response.delete_cookie(COOKIE, path="/")
    return {"ok": True}


@router.get("/me", response_model=UserOut)
def me(user: User = Depends(current_user)):
    return user
