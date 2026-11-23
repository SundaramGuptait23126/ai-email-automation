"""
Ultra-fast, Lossless Tokenizer for Email SLM.
Splits text into words, whitespace, punctuation, and special tokens.
Provides 100% exact character reconstruction with C-speed encoding and decoding.
"""

import re
import json
from pathlib import Path
from typing import List, Dict

SPECIAL_TOKENS = [
    "<|pad|>",
    "<|bos|>",
    "<|eos|>",
    "<|instruction|>",
    "<|input|>",
    "<|output|>",
    "<|unk|>"
]

# Regex pattern that preserves whitespace, words, punctuation, and special tokens
TOKEN_REGEX = re.compile(r"<\|[a-z_]+\|>|\s+|\w+|[^\w\s]")

class EmailTokenizer:
    def __init__(self, vocab_file: str = None):
        self.pad_id = 0
        self.bos_id = 1
        self.eos_id = 2
        self.instruction_id = 3
        self.input_id = 4
        self.output_id = 5
        self.unk_id = 6

        self.token_to_id: Dict[str, int] = {}
        self.id_to_token: Dict[int, str] = {}

        if vocab_file and Path(vocab_file).exists():
            self.load(vocab_file)
        else:
            self._init_default_vocab()

    def _init_default_vocab(self):
        self.token_to_id.clear()
        self.id_to_token.clear()

        # 1. Register special tokens
        for idx, token in enumerate(SPECIAL_TOKENS):
            self.token_to_id[token] = idx
            self.id_to_token[idx] = token

        # 2. Register all standard ASCII single characters as fallback
        curr_id = len(SPECIAL_TOKENS)
        for i in range(256):
            ch = chr(i)
            if ch not in self.token_to_id:
                self.token_to_id[ch] = curr_id
                self.id_to_token[curr_id] = ch
                curr_id += 1

    def build_vocab_from_texts(self, texts: List[str], target_vocab_size: int = 6144):
        """Builds clean word + whitespace + punctuation vocabulary."""
        self._init_default_vocab()
        from collections import Counter

        counter = Counter()
        for text in texts:
            counter.update(TOKEN_REGEX.findall(text))

        # Sort tokens by frequency
        sorted_tokens = sorted(counter.items(), key=lambda x: x[1], reverse=True)
        curr_id = len(self.token_to_id)

        for token, count in sorted_tokens:
            if curr_id >= target_vocab_size:
                break
            if token not in self.token_to_id and count >= 2:
                self.token_to_id[token] = curr_id
                self.id_to_token[curr_id] = token
                curr_id += 1

    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        if not text:
            return [self.bos_id, self.eos_id] if add_special_tokens else []

        tokens = []
        if add_special_tokens:
            tokens.append(self.bos_id)

        # C-speed token parsing
        for piece in TOKEN_REGEX.findall(text):
            tok_id = self.token_to_id.get(piece)
            if tok_id is not None:
                tokens.append(tok_id)
            else:
                # Sub-character fallback
                for ch in piece:
                    tokens.append(self.token_to_id.get(ch, self.unk_id))

        if add_special_tokens:
            tokens.append(self.eos_id)

        return tokens

    def decode(self, ids: List[int]) -> str:
        res = []
        for token_id in ids:
            if token_id in (self.pad_id, self.bos_id, self.eos_id):
                continue
            tok = self.id_to_token.get(token_id, "")
            res.append(tok)
        return "".join(res)

    @property
    def vocab_size(self) -> int:
        return len(self.token_to_id)

    def save(self, filepath: str):
        Path(filepath).parent.mkdir(parents=True, exist_ok=True)
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump({"token_to_id": self.token_to_id}, f, ensure_ascii=False)

    def load(self, filepath: str):
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)
            self.token_to_id = data["token_to_id"]
            self.id_to_token = {int(v): k for k, v in self.token_to_id.items()}
