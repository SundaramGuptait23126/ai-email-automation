import unittest
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from model.config import SLMConfig


class TestSLMConfig(unittest.TestCase):
    def test_default_config_values(self):
        config = SLMConfig()
        self.assertEqual(config.vocab_size, 4096)
        self.assertEqual(config.d_model, 256)
        self.assertEqual(config.n_layers, 6)
        self.assertEqual(config.n_heads, 8)
        self.assertEqual(config.d_ff, 768)
        self.assertEqual(config.max_seq_len, 1024)
        self.assertAlmostEqual(config.dropout, 0.1)
        self.assertTrue(config.tie_word_embeddings)

    def test_custom_config_values(self):
        config = SLMConfig(d_model=512, n_layers=12, n_heads=16)
        self.assertEqual(config.d_model, 512)
        self.assertEqual(config.n_layers, 12)
        self.assertEqual(config.n_heads, 16)


if __name__ == "__main__":
    unittest.main()
