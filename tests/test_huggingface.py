import json
import os
import unittest
from io import BytesIO
from unittest.mock import patch
from urllib.error import HTTPError

from fastapi import HTTPException

from backend.analysis import available_model_list, analyze_text
from backend.huggingface import INFERENCE_URL, classify_news


class HuggingFaceInferenceTests(unittest.TestCase):
    def test_hosted_model_is_listed_only_when_token_is_configured(self):
        with (
            patch.dict(os.environ, {}, clear=True),
            patch("backend.analysis.available_models", return_value={}),
        ):
            self.assertEqual(available_model_list(), [])

        with (
            patch.dict(os.environ, {"HF_TOKEN": "hf-test-token"}, clear=True),
            patch("backend.analysis.available_models", return_value={}),
        ):
            models = available_model_list()

        self.assertEqual(len(models), 1)
        self.assertEqual(models[0]["id"], "hf_roberta_fulltext")
        self.assertEqual(models[0]["setting"], "fulltext")
        self.assertEqual(models[0]["kind"], "hosted")

    def test_analysis_uses_hosted_prediction_without_local_model_files(self):
        hosted_prediction = {"label": "Fake", "probability_real": 0.2}
        with (
            patch.dict(os.environ, {"HF_TOKEN": "hf-test-token"}, clear=True),
            patch("backend.analysis.available_models", return_value={}),
            patch("backend.analysis.classify_news", return_value=hosted_prediction) as classify,
            patch("backend.analysis._fact_checks", return_value={"status": "not_configured", "items": []}),
        ):
            result = analyze_text(
                content="Article body",
                headline="A headline",
                setting="fulltext",
                language="en",
                requested_model=None,
                prior_analyses=[],
                source_url="",
            )

        classify.assert_called_once_with("A headline", "Article body", "hf-test-token")
        self.assertEqual(result["model_label"], "Fake")
        self.assertEqual(result["probability_real"], 0.2)
        self.assertEqual(result["explanations"], [])
        self.assertIn("third-party English classifier", result["limitation"])

    def test_urdu_is_not_sent_to_english_hosted_model_when_language_is_overridden(self):
        with (
            patch.dict(os.environ, {"HF_TOKEN": "hf-test-token"}, clear=True),
            patch("backend.analysis.available_models", return_value={}),
            patch("backend.analysis.classify_news") as classify,
        ):
            with self.assertRaises(HTTPException) as caught:
                analyze_text(
                    content="یہ ایک خبر ہے",
                    headline="",
                    setting="fulltext",
                    language="en",
                    requested_model=None,
                    prior_analyses=[],
                    source_url="",
                )

        self.assertEqual(caught.exception.status_code, 503)
        classify.assert_not_called()

    def test_sends_formatted_article_and_maps_both_classes(self):
        response = BytesIO(
            b'[{"label":"FAKE","score":0.2},{"label":"TRUE","score":0.8}]'
        )
        with patch("backend.huggingface.urlopen", return_value=response) as urlopen:
            result = classify_news("A headline", "Article body", "hf-test-token")

        request = urlopen.call_args.args[0]
        self.assertEqual(request.full_url, INFERENCE_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer hf-test-token")
        self.assertEqual(
            json.loads(request.data),
            {
                "inputs": "<title> A headline <content> Article body <end>",
                "parameters": {"top_k": 2},
            },
        )
        self.assertEqual(result, {"label": "Real", "probability_real": 0.8})

    def test_requires_token_before_making_request(self):
        with patch.dict(os.environ, {}, clear=True), patch("backend.huggingface.urlopen") as urlopen:
            with self.assertRaises(HTTPException) as caught:
                classify_news("Headline", "Body", "")

        self.assertEqual(caught.exception.status_code, 503)
        urlopen.assert_not_called()

    def test_reports_provider_quota_errors(self):
        error = HTTPError(INFERENCE_URL, 429, "Too Many Requests", {}, BytesIO(b""))
        with patch("backend.huggingface.urlopen", side_effect=error):
            with self.assertRaises(HTTPException) as caught:
                classify_news("Headline", "Body", "hf-test-token")

        self.assertEqual(caught.exception.status_code, 503)
        self.assertIn("quota", caught.exception.detail)


if __name__ == "__main__":
    unittest.main()
