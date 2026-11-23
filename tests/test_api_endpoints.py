import unittest
from unittest.mock import MagicMock, patch
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import main
from main import EmailTriageRequest, TriageMetadata, EmailTriageResponse


class TestFastAPIEndpoints(unittest.TestCase):
    def test_health_check_endpoint(self):
        result = main.health_check()
        self.assertIsInstance(result, dict)
        self.assertEqual(result.get("status"), "online")
        self.assertEqual(result.get("service"), "AI Email Automation Backend")
        self.assertIn("active_engine", result)
        self.assertIn("checkpoint_exists", result)
        self.assertIn("gmail_configured", result)

    def test_scan_status_endpoint(self):
        status = main.get_scan_status()
        self.assertIsInstance(status, dict)
        self.assertIn("status", status)
        self.assertIn("emails_processed", status)

    def test_triage_request_model_validation(self):
        req = EmailTriageRequest(
            from_email="user@example.com",
            subject="Help needed with billing",
            body="I was double billed.",
            temperature=0.3
        )
        self.assertEqual(req.from_email, "user@example.com")
        self.assertEqual(req.subject, "Help needed with billing")
        self.assertEqual(req.temperature, 0.3)

    def test_triage_email_endpoint_with_mock_engine(self):
        mock_engine = MagicMock()
        mock_engine.process_email.return_value = {
            "engine": "Mock SLM Engine",
            "raw_generation": '{"category": "Billing"}',
            "parsed": {
                "triage": {
                    "category": "Billing & Payments",
                    "priority": "HIGH",
                    "sentiment": "Concerned",
                    "requires_human_approval": False,
                    "action_items": ["Review charge"]
                },
                "draft_reply": "Hello, we are looking into this."
            }
        }

        with patch("main.engine", mock_engine):
            req = EmailTriageRequest(
                from_email="billing@test.com",
                subject="Refund Request",
                body="Please issue refund for order 123."
            )
            response = main.triage_email(req)
            self.assertIsInstance(response, EmailTriageResponse)
            self.assertEqual(response.sender, "billing@test.com")
            self.assertEqual(response.triage.category, "Billing & Payments")
            self.assertEqual(response.triage.priority, "HIGH")
            self.assertEqual(response.draft_reply, "Hello, we are looking into this.")


if __name__ == "__main__":
    unittest.main()
