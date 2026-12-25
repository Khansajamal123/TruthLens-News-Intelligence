from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi.middleware.cors import CORSMiddleware
from pydantic import ValidationError

from backend.main import AnalysisRequest, _read_performance_rows, app
from backend.security import hash_password, verify_password
from backend.url_extract import fetch_article


class AnalysisRequestTests(unittest.TestCase):
    def test_requires_content_for_selected_input_mode(self):
        with self.assertRaises(ValidationError):
            AnalysisRequest(input_mode="fulltext")

    def test_accepts_headline_or_article(self):
        headline_request = AnalysisRequest(headline="A headline", input_mode="headline")
        article_request = AnalysisRequest(content="An article body", input_mode="fulltext")
        self.assertEqual(headline_request.input_mode, "headline")
        self.assertEqual(article_request.input_mode, "fulltext")


class SecurityTests(unittest.TestCase):
    def test_password_hash_is_salted_and_verified(self):
        first = hash_password("local-development-password")
        second = hash_password("local-development-password")
        self.assertNotEqual(first, second)
        self.assertTrue(verify_password("local-development-password", first))
        self.assertFalse(verify_password("wrong-password", first))


class PerformanceResultsTests(unittest.TestCase):
    def test_reads_numeric_metrics_from_csv_without_pandas(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "results.csv"
            path.write_text(
                "experiment,model_name,accuracy,macro_f1\n"
                "E1,Naive Bayes,0.75,0.72\n",
                encoding="utf-8",
            )

            rows = _read_performance_rows(path)

        self.assertEqual(
            rows,
            [{"experiment": "E1", "model_name": "Naive Bayes", "accuracy": 0.75, "macro_f1": 0.72}],
        )
        self.assertIsInstance(rows[0]["accuracy"], float)


class UrlSafetyTests(unittest.TestCase):
    def test_private_network_url_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "publicly reachable"):
            fetch_article("http://127.0.0.1/")

    def test_unsupported_scheme_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "http:// or https://"):
            fetch_article("file:///C:/Windows/win.ini")


class ExtensionCorsTests(unittest.IsolatedAsyncioTestCase):
    async def test_chrome_extension_origin_can_call_api(self):
        origin = f"chrome-extension://{'a' * 32}"
        middleware = next(item for item in app.user_middleware if item.cls is CORSMiddleware)
        cors = middleware.cls(lambda scope, receive, send: None, **middleware.kwargs)
        messages = []

        async def receive():
            return {"type": "http.request", "body": b"", "more_body": False}

        async def send(message):
            messages.append(message)

        await cors(
            {
                "type": "http",
                "asgi": {"version": "3.0"},
                "http_version": "1.1",
                "method": "OPTIONS",
                "scheme": "http",
                "path": "/api/analyze",
                "raw_path": b"/api/analyze",
                "query_string": b"",
                "headers": [
                    (b"origin", origin.encode()),
                    (b"access-control-request-method", b"POST"),
                    (b"access-control-request-headers", b"content-type"),
                ],
                "client": ("test", 123),
                "server": ("test", 80),
            },
            receive,
            send,
        )
        headers = dict(messages[0]["headers"])
        self.assertEqual(messages[0]["status"], 200)
        self.assertEqual(headers[b"access-control-allow-origin"], origin.encode())


if __name__ == "__main__":
    unittest.main()
