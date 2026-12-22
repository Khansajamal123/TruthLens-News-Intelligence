import unittest

from pydantic import ValidationError

from backend.main import AnalysisRequest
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


class UrlSafetyTests(unittest.TestCase):
    def test_private_network_url_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "publicly reachable"):
            fetch_article("http://127.0.0.1/")

    def test_unsupported_scheme_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "http:// or https://"):
            fetch_article("file:///C:/Windows/win.ini")


if __name__ == "__main__":
    unittest.main()
