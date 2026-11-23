import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from engine.email_engine import EmailAutomationEngine


class TestEmailEngineParser(unittest.TestCase):
    def setUp(self):
        # We can test parser methods directly on the class or an instance without loading PyTorch weights
        self.engine = EmailAutomationEngine.__new__(EmailAutomationEngine)

    def test_clean_json_parsing(self):
        sample_json = '''{
            "triage": {
                "category": "Billing & Payments",
                "priority": "HIGH",
                "sentiment": "Frustrated",
                "requires_human_approval": true,
                "action_items": ["Verify invoice", "Initiate refund"]
            },
            "draft_reply": "Dear Customer, We have received your refund request and are reviewing invoice #1234."
        }'''
        parsed = self.engine._try_parse_json(sample_json)
        self.assertEqual(parsed["triage"]["category"], "Billing & Payments")
        self.assertEqual(parsed["triage"]["priority"], "HIGH")
        self.assertEqual(parsed["triage"]["sentiment"], "Frustrated")
        self.assertTrue(parsed["triage"]["requires_human_approval"])
        self.assertIn("Verify invoice", parsed["triage"]["action_items"])
        self.assertIn("reviewing invoice #1234", parsed["draft_reply"])

    def test_malformed_json_fallback_regex(self):
        # Incomplete / semi-broken JSON string that SLMs sometimes generate
        broken_json = '''
        Here is the output:
        "category": "Technical Support",
        "priority": "CRITICAL",
        "sentiment": "Negative",
        "requires_human_approval": true,
        "action_items": ["Escalate to on-call engineer", "Check system logs"],
        "draft_reply": Dear Customer, our team is currently investigating the outage.
        '''
        parsed = self.engine._try_parse_json(broken_json)
        self.assertEqual(parsed["triage"].get("category"), "Technical Support")
        self.assertEqual(parsed["triage"].get("priority"), "CRITICAL")
        self.assertEqual(parsed["triage"].get("sentiment"), "Negative")
        self.assertTrue(parsed["triage"].get("requires_human_approval"))
        self.assertIn("Dear Customer", parsed["draft_reply"])


if __name__ == "__main__":
    unittest.main()
