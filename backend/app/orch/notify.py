"""Notification engine: in-app notifications, delivered by e-mail too when SMTP is configured."""
import json
import logging
import os
import smtplib
from datetime import datetime, timezone
from email.message import EmailMessage

from sqlalchemy import select
from sqlalchemy.orm import Session

from ..models import Notification, User

log = logging.getLogger("aif.notify")


def notify(db: Session, user_id: int, kind: str, title: str, body: str = "", session_id: int | None = None, commit=True):
    n = Notification(user_id=user_id, kind=kind, title=title, body=body, session_id=session_id)
    db.add(n)
    if commit:
        db.commit()
    return n


def deliver_pending(db: Session) -> int:
    host = os.environ.get("AIF_SMTP_HOST")
    sent = 0
    for n in db.scalars(select(Notification).order_by(Notification.id.desc()).limit(500)):
        if (n.delivered or {}).get("email") or (n.delivered or {}).get("skipped"):
            continue
        if not host:
            n.delivered = {**(n.delivered or {}), "skipped": "no SMTP configured; in-app only"}
            continue
        u = db.get(User, n.user_id)
        msg = EmailMessage()
        msg["Subject"], msg["From"], msg["To"] = f"[AI Factory] {n.title}", os.environ.get("AIF_SMTP_FROM", "ai-factory@localhost"), u.email
        msg.set_content(n.body or n.title)
        try:
            with smtplib.SMTP(host, int(os.environ.get("AIF_SMTP_PORT", "587")), timeout=15) as s:
                if os.environ.get("AIF_SMTP_STARTTLS", "1") == "1":
                    s.starttls()
                if os.environ.get("AIF_SMTP_USER"):
                    s.login(os.environ["AIF_SMTP_USER"], os.environ.get("AIF_SMTP_PASSWORD", ""))
                s.send_message(msg)
            n.delivered = {**(n.delivered or {}), "email": datetime.now(timezone.utc).isoformat()}
            sent += 1
        except Exception as e:  # keep it for a retry
            log.warning(json.dumps({"event": "smtp_failed", "notification": n.id, "error": str(e)}))
    db.commit()
    return sent
