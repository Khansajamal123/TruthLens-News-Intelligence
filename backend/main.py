import csv
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

from fastapi import Depends, FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, ConfigDict, Field, model_validator
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from backend.analysis import analyze_text, available_model_list
from backend.database import Analysis, User, create_tables, get_db
from backend.security import create_token, hash_password, optional_user, require_user, verify_password
from backend.url_extract import fetch_article

ROOT = Path(__file__).resolve().parents[1]
app = FastAPI(title="TruthLens API", version="1.0.0", description="Explainable news-pattern analysis API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_origin_regex=r"chrome-extension://[a-p]{32}",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def startup():
    create_tables()


class RegisterRequest(BaseModel):
    email: str = Field(min_length=5, max_length=254)
    display_name: str = Field(min_length=2, max_length=80)
    password: str = Field(min_length=8, max_length=128)


class LoginRequest(BaseModel):
    email: str
    password: str


class GoogleCredentialRequest(BaseModel):
    credential: str = Field(min_length=20, max_length=10000)


class AnalysisRequest(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    content: str = Field(default="", max_length=30_000)
    headline: str = Field(default="", max_length=500)
    input_mode: Literal["headline", "fulltext"] = "fulltext"
    language: Literal["auto", "en", "ur"] = "auto"
    model_id: str | None = None
    source_url: str = Field(default="", max_length=2_000)

    @model_validator(mode="after")
    def require_text(self):
        if not self.content and not self.headline:
            raise ValueError("Provide a headline or article text.")
        if self.input_mode == "headline" and not self.headline:
            raise ValueError("Headline-only analysis requires a headline.")
        if self.input_mode == "fulltext" and not self.content:
            raise ValueError("Full-article analysis requires article text.")
        return self


class ProfileRequest(BaseModel):
    display_name: str = Field(min_length=2, max_length=80)


class SavedRequest(BaseModel):
    saved: bool


def _account(user: User) -> dict:
    return {"id": user.id, "email": user.email, "display_name": user.display_name}


def _analysis_view(row: Analysis) -> dict:
    findings = json.loads(row.findings)
    return {
        "id": row.id,
        "headline": row.headline,
        "content": row.content,
        "source_url": row.source_url,
        "language": row.language,
        "model_id": row.model_id,
        "prediction": row.prediction,
        "probability_real": row.probability_real,
        "findings": findings,
        "saved": row.saved,
        "created_at": row.created_at.isoformat(),
    }


def _run_analysis(
    request: AnalysisRequest,
    db: Session,
    user: User | None,
):
    previous = []
    if user:
        prior_rows = (
            db.query(Analysis)
            .filter(Analysis.user_id == user.id)
            .order_by(Analysis.created_at.desc())
            .limit(100)
            .all()
        )
        previous = [
            {"id": row.id, "headline": row.headline, "content": row.content}
            for row in prior_rows
        ]
    findings = analyze_text(
        content=request.content,
        headline=request.headline,
        setting=request.input_mode,
        language=request.language,
        requested_model=request.model_id,
        prior_analyses=previous,
        source_url=request.source_url,
    )
    if user is None:
        return {
            "id": None,
            "headline": request.headline,
            "content": request.content,
            "source_url": request.source_url,
            "language": findings["language"]["code"],
            "model_id": findings["model"]["id"],
            "prediction": findings["prediction"],
            "probability_real": findings["probability_real"],
            "findings": findings,
            "saved": False,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
    row = Analysis(
        user_id=user.id,
        headline=request.headline,
        content=request.content,
        source_url=request.source_url,
        language=findings["language"]["code"],
        model_id=findings["model"]["id"],
        prediction=findings["prediction"],
        probability_real=findings["probability_real"],
        findings=json.dumps(findings, ensure_ascii=False),
    )
    db.add(row)
    db.commit()
    db.refresh(row)
    return _analysis_view(row)


@app.get("/api/health")
def health():
    return {"status": "ok", "service": "TruthLens API"}


@app.get("/api/models")
def models():
    return {
        "items": available_model_list(),
        "mode": "heuristics",
        "message": (
            "Free heuristic mode is active. It uses simple English text signals only; "
            "it does not classify news as true or false or call a paid inference provider."
        ),
    }


@app.get("/api/auth/google/config")
def google_config():
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    return {"configured": bool(client_id), "client_id": client_id}


@app.post("/api/auth/google")
def google_login(body: GoogleCredentialRequest, db: Session = Depends(get_db)):
    client_id = os.getenv("GOOGLE_CLIENT_ID", "").strip()
    if not client_id:
        raise HTTPException(
            status_code=503,
            detail="Google sign-in is not configured. Set GOOGLE_CLIENT_ID on the API server.",
        )
    try:
        from google.oauth2 import id_token
        from google.auth.transport import requests

        claims = id_token.verify_oauth2_token(body.credential, requests.Request(), client_id)
    except Exception as exc:
        raise HTTPException(status_code=401, detail="Google credential could not be verified.") from exc

    subject = claims.get("sub")
    email = (claims.get("email") or "").strip().lower()
    display_name = (claims.get("name") or email.split("@")[0]).strip()[:80]
    if not subject or not email or claims.get("email_verified") is not True:
        raise HTTPException(status_code=401, detail="A verified Google email is required.")

    user = db.query(User).filter(User.google_subject == subject).first()
    if user is None:
        user = db.query(User).filter(func.lower(User.email) == email).first()
    if user is None:
        user = User(
            email=email,
            display_name=display_name or "Google user",
            password_hash=None,
            google_subject=subject,
        )
        db.add(user)
    else:
        user.google_subject = subject
        if not user.display_name:
            user.display_name = display_name
    db.commit()
    db.refresh(user)
    return {"token": create_token(user.id), "user": _account(user)}


@app.post("/api/auth/register")
def register(body: RegisterRequest, db: Session = Depends(get_db)):
    email = body.email.strip().lower()
    if not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email):
        raise HTTPException(status_code=422, detail="Enter a valid email address.")
    if db.query(User).filter(func.lower(User.email) == email).first():
        raise HTTPException(status_code=409, detail="An account with this email already exists.")
    user = User(email=email, display_name=body.display_name.strip(), password_hash=hash_password(body.password))
    db.add(user)
    db.commit()
    db.refresh(user)
    return {"token": create_token(user.id), "user": _account(user)}


@app.post("/api/auth/login")
def login(body: LoginRequest, db: Session = Depends(get_db)):
    user = db.query(User).filter(func.lower(User.email) == body.email.strip().lower()).first()
    if user is None or not verify_password(body.password, user.password_hash):
        raise HTTPException(status_code=401, detail="Email or password is incorrect.")
    return {"token": create_token(user.id), "user": _account(user)}


@app.get("/api/auth/me")
def me(user: User = Depends(require_user)):
    return _account(user)


@app.patch("/api/profile")
def update_profile(body: ProfileRequest, user: User = Depends(require_user), db: Session = Depends(get_db)):
    user.display_name = body.display_name.strip()
    db.commit()
    db.refresh(user)
    return _account(user)


@app.post("/api/analyze")
def analyze(
    body: AnalysisRequest,
    db: Session = Depends(get_db),
    user: User | None = Depends(optional_user),
):
    return _run_analysis(body, db, user)


@app.post("/api/analyze-url")
def analyze_url(
    url: str = Query(min_length=8, max_length=2_000),
    input_mode: Literal["headline", "fulltext"] = "fulltext",
    model_id: str | None = None,
    db: Session = Depends(get_db),
    user: User | None = Depends(optional_user),
):
    try:
        article = fetch_article(url)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    body = AnalysisRequest(
        content=article["content"],
        headline=article["headline"],
        input_mode=input_mode,
        model_id=model_id,
        source_url=article["url"],
    )
    result = _run_analysis(body, db, user)
    result["extracted_article"] = {"headline": article["headline"], "content": article["content"]}
    return result


@app.get("/api/history")
def history(
    search: str = Query(default="", max_length=200),
    saved_only: bool = False,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    query = db.query(Analysis).filter(Analysis.user_id == user.id)
    if search:
        pattern = f"%{search}%"
        query = query.filter(or_(Analysis.headline.ilike(pattern), Analysis.content.ilike(pattern)))
    if saved_only:
        query = query.filter(Analysis.saved.is_(True))
    rows = query.order_by(Analysis.created_at.desc()).limit(500).all()
    return {"items": [_analysis_view(row) for row in rows]}


@app.patch("/api/history/{analysis_id}/saved")
def update_saved(
    analysis_id: int,
    body: SavedRequest,
    user: User = Depends(require_user),
    db: Session = Depends(get_db),
):
    row = db.query(Analysis).filter(Analysis.id == analysis_id, Analysis.user_id == user.id).first()
    if row is None:
        raise HTTPException(status_code=404, detail="Analysis was not found.")
    row.saved = body.saved
    db.commit()
    return {"id": row.id, "saved": row.saved}


@app.get("/api/dashboard")
def dashboard(user: User | None = Depends(optional_user), db: Session = Depends(get_db)):
    if user is None:
        return {
            "total_analyzed": 0,
            "potentially_misleading": 0,
            "likely_reliable_style": 0,
            "recent": [],
            "performance": _performance_rows(),
            "models_available": available_model_list(),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
    query = db.query(Analysis).filter(Analysis.user_id == user.id)
    total = query.count()
    classifier_results = query.filter(Analysis.probability_real.isnot(None))
    flagged = classifier_results.filter(Analysis.probability_real < 0.5).count()
    likely_reliable = classifier_results.filter(Analysis.probability_real >= 0.5).count()
    recent = query.order_by(Analysis.created_at.desc()).limit(6).all()
    return {
        "total_analyzed": total,
        "potentially_misleading": flagged,
        "likely_reliable_style": likely_reliable,
        "recent": [_analysis_view(row) for row in recent],
        "performance": _performance_rows(),
        "models_available": available_model_list(),
        "generated_at": datetime.now(timezone.utc).isoformat(),
    }


def _read_performance_rows(path: Path):
    numeric_columns = {
        "accuracy",
        "macro_f1",
        "roc_auc",
        "fake_precision",
        "fake_recall",
        "fake_f1",
        "real_precision",
        "real_recall",
        "real_f1",
    }
    with path.open(encoding="utf-8-sig", newline="") as results_file:
        rows = list(csv.DictReader(results_file))
    for row in rows:
        for column in numeric_columns:
            value = row.get(column)
            if value not in (None, ""):
                row[column] = float(value)
    return rows


def _performance_rows():
    performance_path = ROOT / "results" / "results_table.csv"
    if performance_path.exists():
        return _read_performance_rows(performance_path)
    return []


@app.get("/api/performance")
def performance():
    path = ROOT / "results" / "results_table.csv"
    if not path.exists():
        return {"items": [], "message": "No evaluation results yet. Train the models first."}
    return {"items": _read_performance_rows(path), "message": ""}
