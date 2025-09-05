---
license: mit
datasets:
- hotal/linux_commands
language:
- en
metrics:
- chrf
base_model:
- openai/gpt-oss-120b
new_version: tencent/Hunyuan-1.8B-Instruct
pipeline_tag: text-classification
library_name: fastai
---
Alright — I’ll give you a from-scratch, minimal Large Language Model (LLM) in Python using PyTorch so you can understand how it works inside.

We’ll cover:

Core concepts (tokenization, embeddings, attention, output generation)

Code for a tiny GPT-like model

Training & inference demo

### 1. Core Concepts Behind LLM
- Tokenization → Convert text into integer IDs.

- Embedding Layer → Map token IDs to vector representations.

- Self-Attention → Let tokens “see” each other and learn context.

- Feed-Forward Network → Process attention output.

- Stack Multiple Layers → More depth → better learning.

- Language Modeling Head → Predict next token probabilities.

### 2. Minimal GPT-like Model (Python Code)
```python
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------- Tokenizer ----------------
class SimpleTokenizer:
    def __init__(self, text):
        chars = sorted(list(set(text)))
        self.stoi = {ch: i for i, ch in enumerate(chars)}
        self.itos = {i: ch for ch, i in self.stoi.items()}
    
    def encode(self, s):
        return [self.stoi[c] for c in s]
    
    def decode(self, ids):
        return ''.join([self.itos[i] for i in ids])

# ---------------- GPT Block ----------------
class SelfAttention(nn.Module):
    def __init__(self, embed_size, heads):
        super().__init__()
        self.heads = heads
        self.embed_size = embed_size
        self.head_dim = embed_size // heads
        
        self.query = nn.Linear(embed_size, embed_size)
        self.key = nn.Linear(embed_size, embed_size)
        self.value = nn.Linear(embed_size, embed_size)
        self.fc_out = nn.Linear(embed_size, embed_size)

    def forward(self, x):
        B, T, C = x.shape
        Q = self.query(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        K = self.key(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        V = self.value(x).view(B, T, self.heads, self.head_dim).transpose(1, 2)
        
        attn_scores = (Q @ K.transpose(-2, -1)) / (self.head_dim ** 0.5)
        mask = torch.tril(torch.ones(T, T)).to(x.device)  # causal mask
        attn_scores = attn_scores.masked_fill(mask == 0, float('-inf'))
        
        attn = torch.softmax(attn_scores, dim=-1)
        out = attn @ V
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.fc_out(out)

class TransformerBlock(nn.Module):
    def __init__(self, embed_size, heads, ff_hidden):
        super().__init__()
        self.attn = SelfAttention(embed_size, heads)
        self.norm1 = nn.LayerNorm(embed_size)
        self.norm2 = nn.LayerNorm(embed_size)
        self.ff = nn.Sequential(
            nn.Linear(embed_size, ff_hidden),
            nn.ReLU(),
            nn.Linear(ff_hidden, embed_size)
        )
    
    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        x = x + self.ff(self.norm2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, embed_size=64, heads=4, depth=2, ff_hidden=256, block_size=64):
        super().__init__()
        self.token_emb = nn.Embedding(vocab_size, embed_size)
        self.pos_emb = nn.Embedding(block_size, embed_size)
        self.blocks = nn.Sequential(*[
            TransformerBlock(embed_size, heads, ff_hidden) for _ in range(depth)
        ])
        self.ln_f = nn.LayerNorm(embed_size)
        self.fc_out = nn.Linear(embed_size, vocab_size)
        self.block_size = block_size

    def forward(self, idx):
        B, T = idx.shape
        tok_emb = self.token_emb(idx)
        pos = torch.arange(T, device=idx.device)
        pos_emb = self.pos_emb(pos)
        x = tok_emb + pos_emb
        x = self.blocks(x)
        x = self.ln_f(x)
        logits = self.fc_out(x)
        return logits

    def generate(self, idx, max_new_tokens):
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]
            logits = self(idx_cond)
            logits = logits[:, -1, :]
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat((idx, next_id), dim=1)
        return idx

# ---------------- Training Example ----------------
text = "hello world. this is a tiny gpt model."
tokenizer = SimpleTokenizer(text)
data = torch.tensor(tokenizer.encode(text), dtype=torch.long)

block_size = 16
vocab_size = len(tokenizer.stoi)
model = MiniGPT(vocab_size, block_size=block_size)

optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

for step in range(300):
    ix = torch.randint(0, len(data) - block_size - 1, (1,))
    x = data[ix:ix+block_size].unsqueeze(0)
    y = data[ix+1:ix+block_size+1].unsqueeze(0)
    
    logits = model(x)
    loss = F.cross_entropy(logits.view(-1, vocab_size), y.view(-1))
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if step % 50 == 0:
        print(f"Step {step}, Loss: {loss.item():.4f}")

# ---------------- Generate Text ----------------
start_text = "hello"
input_ids = torch.tensor([tokenizer.encode(start_text)], dtype=torch.long)
generated = model.generate(input_ids, max_new_tokens=20)
print("Generated:", tokenizer.decode(generated[0].tolist()))

```
### 3. How This Works
- Tokenizer → Turns characters into IDs (very simple for demo).

- Embedding Layer → Converts IDs to dense vectors.

- Self-Attention → Lets tokens attend to previous tokens only (causal mask).

- Transformer Blocks → Stack of attention + feed-forward.

- Training Loop → Learns to predict next token.

- Generate Method → Produces text one token at a time.

✅ This is a minimal GPT — real LLMs have:

- More depth (96+ layers)

- Much bigger embeddings (e.g., 12288 dims in GPT-3)

- Mixed precision training

- Billion+ parameters

- Trained on trillions of tokens

If you want, I can next make a larger and trainable-from-file LLM that:

Uses Byte Pair Encoding (BPE) tokenization

Loads a custom dataset

Trains a real multi-layer Transformer
so you can train it on your own text corpus.