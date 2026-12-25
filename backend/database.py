import os
from pathlib import Path

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, sessionmaker
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{ROOT / 'backend' / 'truthlens.db'}")
engine_options = {"connect_args": {"check_same_thread": False}} if DATABASE_URL.startswith("sqlite") else {}
engine = create_engine(DATABASE_URL, pool_pre_ping=True, **engine_options)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "users"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    email: Mapped[str] = mapped_column(String(254), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(80))
    password_hash: Mapped[str | None] = mapped_column(String(160), nullable=True)
    google_subject: Mapped[str | None] = mapped_column(String(255), unique=True, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


class Analysis(Base):
    __tablename__ = "analyses"

    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    user_id: Mapped[int | None] = mapped_column(ForeignKey("users.id"), nullable=True, index=True)
    headline: Mapped[str] = mapped_column(Text, default="")
    content: Mapped[str] = mapped_column(Text)
    source_url: Mapped[str] = mapped_column(Text, default="")
    language: Mapped[str] = mapped_column(String(8), default="en")
    model_id: Mapped[str] = mapped_column(String(100))
    prediction: Mapped[str] = mapped_column(String(32))
    probability_real: Mapped[float | None] = mapped_column(Float, nullable=True)
    findings: Mapped[str] = mapped_column(Text)
    saved: Mapped[bool] = mapped_column(Boolean, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))


def create_tables():
    Base.metadata.create_all(bind=engine)
    if engine.dialect.name == "sqlite":
        with engine.begin() as connection:
            analysis_columns = {
                row[1]: row for row in connection.execute(text("PRAGMA table_info(analyses)")).fetchall()
            }
            probability_column = analysis_columns.get("probability_real")
            if probability_column and probability_column[3]:
                # SQLite cannot drop NOT NULL directly, so rebuild the table and keep its rows.
                connection.execute(text("""
                    CREATE TABLE analyses_new (
                        id INTEGER NOT NULL PRIMARY KEY,
                        user_id INTEGER,
                        headline TEXT NOT NULL,
                        content TEXT NOT NULL,
                        source_url TEXT NOT NULL,
                        language VARCHAR(8) NOT NULL,
                        model_id VARCHAR(100) NOT NULL,
                        prediction VARCHAR(32) NOT NULL,
                        probability_real FLOAT,
                        findings TEXT NOT NULL,
                        saved BOOLEAN NOT NULL,
                        created_at DATETIME NOT NULL,
                        FOREIGN KEY(user_id) REFERENCES users (id)
                    )
                """))
                connection.execute(text("""
                    INSERT INTO analyses_new (
                        id, user_id, headline, content, source_url, language, model_id,
                        prediction, probability_real, findings, saved, created_at
                    )
                    SELECT
                        id, user_id, headline, content, source_url, language, model_id,
                        prediction, probability_real, findings, saved, created_at
                    FROM analyses
                """))
                connection.execute(text("DROP TABLE analyses"))
                connection.execute(text("ALTER TABLE analyses_new RENAME TO analyses"))
                connection.execute(text(
                    "CREATE INDEX IF NOT EXISTS ix_analyses_user_id ON analyses (user_id)"
                ))

            columns = {row[1] for row in connection.execute(text("PRAGMA table_info(users)")).fetchall()}
            if "google_subject" not in columns:
                connection.execute(text("ALTER TABLE users ADD COLUMN google_subject VARCHAR(255)"))
            if "password_hash" in columns:
                connection.execute(text("PRAGMA ignore_check_constraints = ON"))
    elif engine.dialect.name == "postgresql":
        with engine.begin() as connection:
            connection.execute(text("ALTER TABLE analyses ALTER COLUMN probability_real DROP NOT NULL"))


def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
