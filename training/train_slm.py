"""
Multi-Core Accelerated Training Pipeline with Target-Only Masking for Custom Email SLM.
Trained on 12,000 diverse, multi-sector training pairs.
Optimized for 16-Core CPU parallel execution (14 threads).
"""

import os
import sys
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import json
import time
import torch
from torch.utils.data import Dataset, DataLoader
from model.config import SLMConfig
from model.tokenizer import EmailTokenizer
from model.slm_transformer import EmailSLM

DATA_PATH = PROJECT_ROOT / "data" / "email_slm_dataset.jsonl"
CHECKPOINT_DIR = PROJECT_ROOT / "checkpoints"

# Maximize multi-core CPU utilization (14 threads on 16-core machine)
num_threads = max(1, (os.cpu_count() or 4) - 2)
torch.set_num_threads(num_threads)

class MaskedEmailDataset(Dataset):
    """
    Dataset with Target-Only Masking:
    - Inputs: Full sequence [instruction + input + output + eos]
    - Targets: Prompt tokens are replaced with -100 (ignored in loss), only output tokens are trained!
    """
    def __init__(self, data_path: Path, tokenizer: EmailTokenizer, max_seq_len: int = 384):
        self.tokenizer = tokenizer
        self.max_seq_len = max_seq_len
        self.samples = []

        print(f"Loading and masking instruction dataset from {data_path.name}...", flush=True)
        start_t = time.time()
        with open(data_path, "r", encoding="utf-8") as f:
            for line in f:
                item = json.loads(line)
                prompt_prefix = (
                    f"<|instruction|>\n{item['instruction']}\n"
                    f"<|input|>\n{item['input']}\n"
                    f"<|output|>\n"
                )
                output_suffix = f"{item['output']}\n<|eos|>"

                prefix_ids = tokenizer.encode(prompt_prefix)
                suffix_ids = tokenizer.encode(output_suffix)

                full_ids = prefix_ids + suffix_ids
                target_ids = [-100] * len(prefix_ids) + suffix_ids

                if len(full_ids) > max_seq_len:
                    full_ids = full_ids[:max_seq_len]
                    target_ids = target_ids[:max_seq_len]

                self.samples.append((full_ids, target_ids))

        elapsed = time.time() - start_t
        print(f"✅ Prepared {len(self.samples)} instruction-masked samples in {elapsed:.2f}s.", flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        full_ids, target_ids = self.samples[idx]
        return torch.tensor(full_ids, dtype=torch.long), torch.tensor(target_ids, dtype=torch.long)

def collate_masked(batch, pad_id=0):
    max_len = max(len(x[0]) for x in batch)
    padded_inputs = []
    padded_targets = []

    for inp, tgt in batch:
        pad_len = max_len - len(inp)
        p_inp = torch.cat([inp, torch.full((pad_len,), pad_id, dtype=torch.long)])
        p_tgt = torch.cat([tgt, torch.full((pad_len,), -100, dtype=torch.long)])
        padded_inputs.append(p_inp)
        padded_targets.append(p_tgt)

    return torch.stack(padded_inputs), torch.stack(padded_targets)

def train(
    epochs: int = 3,
    batch_size: int = 16,
    lr: float = 6e-4,
    d_model: int = 192,
    n_layers: int = 4,
    n_heads: int = 6,
    max_seq_len: int = 384,
    vocab_size_target: int = 5120
):
    print("=" * 65, flush=True)
    print("🚀 TARGET-MASKED MULTI-CORE SLM RETRAINING PIPELINE", flush=True)
    print(f"⚡ CPU Threads: {num_threads} | Batch Size: {batch_size} | Epochs: {epochs}", flush=True)
    print("=" * 65, flush=True)

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device}", flush=True)

    # 1. Build Tokenizer from diverse multi-sector corpus
    print("\n[Step 1/3] Compiling Tokenizer from diverse multi-sector corpus...", flush=True)
    tokenizer = EmailTokenizer()
    texts_for_vocab = []
    with open(DATA_PATH, "r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            d = json.loads(line)
            texts_for_vocab.append(d["instruction"] + " " + d["input"] + " " + d["output"])
            if idx > 6000:
                break
    tokenizer.build_vocab_from_texts(texts_for_vocab, target_vocab_size=vocab_size_target)
    tokenizer.save(str(CHECKPOINT_DIR / "tokenizer.json"))
    print(f"✅ Tokenizer compiled! Vocabulary: {tokenizer.vocab_size} tokens", flush=True)

    # 2. Configure Model Architecture
    config = SLMConfig(
        vocab_size=tokenizer.vocab_size,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_model * 3,
        max_seq_len=max_seq_len,
        dropout=0.05
    )

    model = EmailSLM(config).to(device)
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"\n[Step 2/3] Initialized Transformer: {param_count / 1e6:.2f} Million Parameters", flush=True)

    # 3. Prepare DataLoader
    dataset = MaskedEmailDataset(DATA_PATH, tokenizer, max_seq_len=max_seq_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_masked)
    total_steps = epochs * len(dataloader)
    print(f"Total Batches per Epoch: {len(dataloader)} (Batch size: {batch_size})", flush=True)

    # 4. Optimizer & Cosine Scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=2e-5)

    # 5. Training Loop
    print("\n[Step 3/3] Training In Progress...", flush=True)
    start_time = time.time()
    best_loss = float("inf")

    for epoch in range(1, epochs + 1):
        epoch_start = time.time()
        total_loss = 0.0
        model.train()

        for step, (inputs, targets) in enumerate(dataloader, 1):
            inputs, targets = inputs.to(device), targets.to(device)

            optimizer.zero_grad()
            logits, loss = model(inputs, targets=targets)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            total_loss += loss.item()

            if step % 50 == 0 or step == len(dataloader):
                cur_loss = total_loss / step
                print(f"  Epoch [{epoch:02d}/{epochs:02d}] Step [{step:03d}/{len(dataloader)}] - Target Loss: {cur_loss:.4f} - LR: {scheduler.get_last_lr()[0]:.6f}", flush=True)

        avg_loss = total_loss / len(dataloader)
        epoch_time = time.time() - epoch_start
        print(f"==> Epoch [{epoch:02d}/{epochs:02d}] Completed in {epoch_time:.1f}s | Average Target Loss: {avg_loss:.4f}", flush=True)

        if avg_loss < best_loss:
            best_loss = avg_loss
            torch.save({
                "model_state_dict": model.state_dict(),
                "config": config,
                "vocab_size": tokenizer.vocab_size
            }, CHECKPOINT_DIR / "best_email_slm.pt")
            print(f"  ⭐ New Best Checkpoint Saved! (Target Loss: {best_loss:.4f})", flush=True)

    total_time = time.time() - start_time
    print("\n" + "=" * 65, flush=True)
    print(f"🎉 TRAINING COMPLETE in {total_time:.1f} seconds! Best Target Loss: {best_loss:.4f}", flush=True)
    print(f"Model Checkpoint saved to: {CHECKPOINT_DIR / 'best_email_slm.pt'}", flush=True)
    print("=" * 65, flush=True)

    return model, tokenizer

if __name__ == "__main__":
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    train(epochs=epochs, batch_size=16)
