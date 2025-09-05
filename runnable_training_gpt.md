Awesome — below is a complete, runnable training script that turns the toy LLM into a trainable, small GPT-style model using a real tiny dataset (Tiny Shakespeare). It uses plain PyTorch, a lightweight BPE tokenizer from the tokenizers library (fast), and a standard training loop with checkpoint saving and generation. I keep it practical so you can run it on a laptop or a single GPU.

- What this gives you

- BPE tokenization (subword) so model generalizes

- Dataset loading & batching

- Transformer (GPT-like) model with causal attention

- Training loop with logging, checkpointing, and sampling/generation

- Tips to scale (mixed precision, gradient accumulation)

Quick setup (run before the script)
```bash
# create a venv or use your conda env
pip install torch tokenizers tqdm numpy
```
# If you have GPU and want speed:
# pip install torch --index-url https://download.pytorch.org/whl/cu121  # or follow official install
Trainable mini-GPT script (train_mini_gpt.py)
Save this as train_mini_gpt.py and run python train_mini_gpt.py.

```python
"""
train_mini_gpt.py
Train a small GPT-like model on Tiny Shakespeare for learning purposes.
Requirements: torch, tokenizers, tqdm, numpy
"""

import os
import math
import time
import torch
import torch.nn as nn
import torch.nn.functional as F
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from tokenizers.processors import TemplateProcessing
from tqdm import tqdm
import numpy as np

# -------------------------
# Config
# -------------------------
class Config:
    data_file = "tiny_shakespeare.txt"   # will create if missing
    vocab_size = 8000
    block_size = 128         # context length
    batch_size = 32
    n_layers = 6
    n_heads = 8
    embed_dim = 256
    ff_hidden = 1024
    lr = 3e-4
    max_steps = 5000
    eval_interval = 500
    checkpoint_dir = "checkpoints"
    device = "cuda" if torch.cuda.is_available() else "cpu"
    save_every = 1000
    seed = 42

cfg = Config()

# -------------------------
# Download Tiny Shakespeare (if not present)
# -------------------------
# tiny-shakespeare specialized small dataset for language modeling
if not os.path.exists(cfg.data_file):
    print("Downloading tiny shakespeare...")
    import urllib.request
    url = "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt"
    urllib.request.urlretrieve(url, cfg.data_file)
    print("Downloaded to", cfg.data_file)

# -------------------------
# Build / Load BPE Tokenizer
# -------------------------
tokenizer_path = "tokenizer.json"
if not os.path.exists(tokenizer_path):
    print("Training BPE tokenizer...")
    # read raw text
    with open(cfg.data_file, "r", encoding="utf-8") as f:
        text = f.read()
    # initialize tokenizer
    tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel()  # robust for text
    trainer = trainers.BpeTrainer(vocab_size=cfg.vocab_size, special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"])
    # train
    tokenizer.train_from_iterator([text], trainer=trainer)
    # post-processing so encode/decode play nice
    tokenizer.post_processor = TemplateProcessing(
        single="[BOS] $A [EOS]",
        pair="[BOS] $A [EOS] $B:1 [EOS]:1",
        special_tokens=[("[BOS]", tokenizer.token_to_id("[BOS]")), ("[EOS]", tokenizer.token_to_id("[EOS]"))]
    )
    tokenizer.save(tokenizer_path)
    print("Tokenizer saved ->", tokenizer_path)
else:
    tokenizer = Tokenizer.from_file(tokenizer_path)
    print("Loaded tokenizer from", tokenizer_path)

# helpers
def encode_str(s):
    return tokenizer.encode(s).ids

def decode_ids(ids):
    return tokenizer.decode(ids)

vocab_size = tokenizer.get_vocab_size()
print("Vocab size:", vocab_size)

# -------------------------
# Prepare dataset (tokenized)
# -------------------------
with open(cfg.data_file, "r", encoding="utf-8") as f:
    raw_text = f.read()

# Tokenize entire dataset (one long sequence)
print("Tokenizing dataset (this may take a bit)...")
encoded = tokenizer.encode(raw_text).ids
data = np.array(encoded, dtype=np.int64)
print("Total tokens:", len(data))

# train/val split
n = len(data)
train_data = data[: int(0.9*n)]
val_data   = data[int(0.9*n):]

# -------------------------
# Data sampler / batches
# -------------------------
def get_batch(split="train"):
    ds = train_data if split=="train" else val_data
    ix = np.random.randint(0, len(ds) - cfg.block_size, size=cfg.batch_size)
    x = np.stack([ds[i:i+cfg.block_size] for i in ix])
    y = np.stack([ds[i+1:i+cfg.block_size+1] for i in ix])
    x = torch.tensor(x, dtype=torch.long).to(cfg.device)
    y = torch.tensor(y, dtype=torch.long).to(cfg.device)
    return x, y

# -------------------------
# Model Definition (GPT-like)
# -------------------------
class CausalSelfAttention(nn.Module):
    def __init__(self, embed_dim, n_heads):
        super().__init__()
        assert embed_dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = embed_dim // n_heads
        self.qkv = nn.Linear(embed_dim, 3*embed_dim)
        self.out = nn.Linear(embed_dim, embed_dim)
        self.register_buffer("mask", torch.tril(torch.ones(cfg.block_size, cfg.block_size)).unsqueeze(0).unsqueeze(0))

    def forward(self, x):
        B, T, C = x.size()
        qkv = self.qkv(x)  # B, T, 3C
        q, k, v = qkv.chunk(3, dim=-1)
        # reshape for heads
        q = q.view(B, T, self.n_heads, self.head_dim).transpose(1,2)  # B, nh, T, hd
        k = k.view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        v = v.view(B, T, self.n_heads, self.head_dim).transpose(1,2)
        attn_scores = (q @ k.transpose(-2,-1)) / math.sqrt(self.head_dim)  # B, nh, T, T
        mask = self.mask[:, :, :T, :T].to(attn_scores.device)
        attn_scores = attn_scores.masked_fill(mask == 0, float("-inf"))
        attn = torch.softmax(attn_scores, dim=-1)
        out = attn @ v  # B, nh, T, hd
        out = out.transpose(1,2).contiguous().view(B, T, C)
        return self.out(out)

class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, n_heads, ff_hidden):
        super().__init__()
        self.attn = CausalSelfAttention(embed_dim, n_heads)
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ff = nn.Sequential(
            nn.Linear(embed_dim, ff_hidden),
            nn.GELU(),
            nn.Linear(ff_hidden, embed_dim)
        )
        self.ln2 = nn.LayerNorm(embed_dim)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.ff(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_dim, n_heads, n_layers, ff_hidden, block_size):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_dim)
        self.pos_emb = nn.Embedding(block_size, embed_dim)
        self.blocks = nn.ModuleList([TransformerBlock(embed_dim, n_heads, ff_hidden) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, vocab_size, bias=False)
        self.block_size = block_size

    def forward(self, idx):
        B, T = idx.size()
        assert T <= self.block_size
        tok = self.token_emb(idx)          # B, T, C
        pos = self.pos_emb(torch.arange(T, device=idx.device))[None, :, :]  # 1, T, C
        x = tok + pos
        for block in self.blocks:
            x = block(x)
        x = self.ln_f(x)
        logits = self.head(x)  # B, T, vocab
        return logits

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)  # B, T, V
            logits = logits[:, -1, :] / (temperature if temperature>0 else 1.0)
            if top_k is not None:
                v, _ = torch.topk(logits, top_k)
                minv = v[:, -1].unsqueeze(-1)
                logits = torch.where(logits < minv, torch.full_like(logits, -1e10), logits)
            probs = F.softmax(logits, dim=-1)
            nxt = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, nxt], dim=1)
        return idx

# -------------------------
# Instantiate model and optimizer
# -------------------------
torch.manual_seed(cfg.seed)
model = MiniGPT(vocab_size=vocab_size, embed_dim=cfg.embed_dim, n_heads=cfg.n_heads,
                n_layers=cfg.n_layers, ff_hidden=cfg.ff_hidden, block_size=cfg.block_size)
model = model.to(cfg.device)

optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)

# optionally enable mixed precision if GPU available
use_amp = (cfg.device.startswith("cuda"))
scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

# -------------------------
# Training loop
# -------------------------
os.makedirs(cfg.checkpoint_dir, exist_ok=True)

def estimate_loss():
    model.eval()
    out = {}
    for split in ("train","val"):
        losses = []
        iters = 50
        for _ in range(iters):
            xb, yb = get_batch(split)
            with torch.no_grad():
                logits = model(xb)
                loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
            losses.append(loss.item())
        out[split] = sum(losses)/len(losses)
    model.train()
    return out

step = 0
pbar = tqdm(total=cfg.max_steps)
while step < cfg.max_steps:
    xb, yb = get_batch("train")
    optimizer.zero_grad()
    if use_amp:
        with torch.cuda.amp.autocast():
            logits = model(xb)
            loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
    else:
        logits = model(xb)
        loss = F.cross_entropy(logits.view(-1, vocab_size), yb.view(-1))
        loss.backward()
        optimizer.step()

    if step % cfg.eval_interval == 0:
        losses = estimate_loss()
        tqdm.write(f"step {step} train_loss {losses['train']:.4f} val_loss {losses['val']:.4f}")

        # sample generation
        context = "The"
        context_ids = torch.tensor([encode_str(context)], dtype=torch.long).to(cfg.device)
        # pad/truncate context as necessary
        if context_ids.size(1) > cfg.block_size:
            context_ids = context_ids[:, -cfg.block_size:]
        out_ids = model.generate(context_ids, max_new_tokens=100, temperature=0.8, top_k=50)
        text = decode_ids(out_ids[0].tolist())
        tqdm.write("SAMPLE:\n" + text + "\n" + "-"*40)

    if step % cfg.save_every == 0 or step==cfg.max_steps-1:
        ckpt = os.path.join(cfg.checkpoint_dir, f"ckpt_step{step}.pt")
        torch.save(model.state_dict(), ckpt)
        tqdm.write(f"Saved checkpoint: {ckpt}")

    step += 1
    pbar.update(1)

pbar.close()
print("Training finished.")
```
### Notes, tips & explanations
## Tokenizer
- We use a BPE (byte-pair encoding) tokenizer for subword segmentation — much better than character-level for real text.

- The tokenizer is trained once and saved to tokenizer.json.

## Model
- The model is causal (autoregressive) — uses lower-triangular mask so it only attends to past tokens.

- block_size is the context length. Increase to let model use longer context (costs memory).

## Training
- Uses simple cross-entropy next-token prediction.

- estimate_loss() evaluates train/val loss on small samples.

- generate() does ancestral sampling with optional top_k and temperature.

### Scaling and performance
- If GPU available, train there (cfg.device auto-detects).

- For larger runs:

- Use mixed precision (AMP) — code already supports it via use_amp.

- Increase batch_size, embed_dim, n_layers, ff_hidden.

- Consider gradient accumulation if GPU memory is limited.

- Use learning rate schedulers (e.g., cosine with warmup).

- For very large models, use more advanced libraries (accelerate, DeepSpeed, OSS).

## Safety & practicality
- This is an educational toy LLM — not state-of-the-art. For production-scale LLMs you need much more compute and data.

- Always monitor training for divergence (loss exploding) and reduce lr if needed.

- If you want, next I can:

- Convert tokenization to Hugging Face tokenizers BPE + save format compatible with transformers.

- Hook up the training loop to torch.utils.data.Dataset for streaming large corpora.

- Show how to fine-tune a pretrained small transformer instead of training from scratch (faster, better).

- Add checkpoint resume, LR scheduler, and tensorboard / wandb logging.

Which of those do you want next?