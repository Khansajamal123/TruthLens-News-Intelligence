import os
import unittest
from unittest.mock import patch

from fastapi import HTTPException
from sqlalchemy import create_engine, text

from backend.analysis import HEURISTIC_MODEL_ID, analyze_text, available_model_list
from backend.database import create_tables
from backend.main import models as models_endpoint


class HeuristicAnalysisTests(unittest.TestCase):
    def test_analysis_returns_signals_without_using_configured_provider_tokens(self):
        with patch.dict(
            os.environ,
            {"HF_TOKEN": "unused-token", "GOOGLE_FACT_CHECK_API_KEY": "unused-key"},
            clear=True,
        ):
            result = analyze_text(
                content="The government announced an unbelievable policy today.",
                headline="Shocking policy revealed",
                setting="fulltext",
                language="auto",
                requested_model=None,
                prior_analyses=[],
                source_url="",
            )

        self.assertEqual(available_model_list(), [])
        self.assertEqual(result["prediction"], "Heuristic signals only")
        self.assertEqual(result["model"]["id"], HEURISTIC_MODEL_ID)
        self.assertEqual(result["model"]["kind"], "heuristic")
        self.assertIsNone(result["probability_real"])
        self.assertTrue(result["signals"]["clickbait"]["flagged"])
        self.assertEqual(result["external_evidence"]["status"], "disabled")

    def test_heuristic_mode_rejects_requested_classifier(self):
        with self.assertRaises(HTTPException) as caught:
            analyze_text(
                content="Article body",
                headline="A headline",
                setting="fulltext",
                language="en",
                requested_model="hf_roberta_fulltext",
                prior_analyses=[],
                source_url="",
            )

        self.assertEqual(caught.exception.status_code, 400)
        self.assertIn("disabled", caught.exception.detail)

    def test_models_endpoint_stays_in_free_mode_when_hf_token_is_present(self):
        with patch.dict(os.environ, {"HF_TOKEN": "unused-token"}, clear=True):
            response = models_endpoint()

        self.assertEqual(response["items"], [])
        self.assertEqual(response["mode"], "heuristics")
        self.assertIn("paid inference provider", response["message"])


class AnalysisDatabaseMigrationTests(unittest.TestCase):
    def test_sqlite_migration_allows_heuristics_without_losing_existing_rows(self):
        engine = create_engine("sqlite:///:memory:")
        with engine.begin() as connection:
            connection.execute(text("""
                CREATE TABLE analyses (
                    id INTEGER NOT NULL PRIMARY KEY,
                    user_id INTEGER,
                    headline TEXT NOT NULL,
                    content TEXT NOT NULL,
                    source_url TEXT NOT NULL,
                    language VARCHAR(8) NOT NULL,
                    model_id VARCHAR(100) NOT NULL,
                    prediction VARCHAR(32) NOT NULL,
                    probability_real FLOAT NOT NULL,
                    findings TEXT NOT NULL,
                    saved BOOLEAN NOT NULL,
                    created_at DATETIME NOT NULL,
                    FOREIGN KEY(user_id) REFERENCES users (id)
                )
            """))
            connection.execute(text("""
                INSERT INTO analyses (
                    id, user_id, headline, content, source_url, language, model_id,
                    prediction, probability_real, findings, saved, created_at
                ) VALUES (
                    7, NULL, 'Old headline', 'Old body', '', 'en', 'old_model',
                    'Likely reliable style', 0.8, '{}', 0, '2026-01-01 00:00:00'
                )
            """))

        try:
            with patch("backend.database.engine", engine):
                create_tables()

            with engine.begin() as connection:
                columns = {
                    row[1]: row
                    for row in connection.execute(text("PRAGMA table_info(analyses)")).fetchall()
                }
                self.assertEqual(columns["probability_real"][3], 0)
                old_row = connection.execute(
                    text("SELECT headline, probability_real FROM analyses WHERE id = 7")
                ).one()
                self.assertEqual(tuple(old_row), ("Old headline", 0.8))
                connection.execute(text("""
                    INSERT INTO analyses (
                        id, user_id, headline, content, source_url, language, model_id,
                        prediction, probability_real, findings, saved, created_at
                    ) VALUES (
                        8, NULL, 'New headline', 'New body', '', 'en', 'free_heuristics',
                        'Heuristic signals only', NULL, '{}', 0, '2026-01-02 00:00:00'
                    )
                """))
                self.assertIsNone(connection.execute(
                    text("SELECT probability_real FROM analyses WHERE id = 8")
                ).scalar_one())
        finally:
            engine.dispose()


if __name__ == "__main__":
    unittest.main()
