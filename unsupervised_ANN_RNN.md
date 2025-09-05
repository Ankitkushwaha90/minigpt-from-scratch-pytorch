Thought for a few seconds
Nice — below is a complete, runnable PyTorch example that combines an RNN (LSTM) with a small ANN (fully-connected layers) to build an unsupervised sequence autoencoder.
This is unsupervised because the model learns to reconstruct input sequences (no labels required). The LSTM acts as the sequence encoder/decoder (RNN), and the dense (ANN) layers form the latent projection and reconstruction bridge.

What it does

- Creates a synthetic dataset of noisy sine waves (sequence data).

- Encodes each sequence with an LSTM encoder.

- Uses an ANN (fully connected) to map the encoder hidden state → latent → decoder initial state.

- Decodes with an LSTM to reconstruct the original sequence.

- Trains with reconstruction (MSE) loss (unsupervised).

- Saves a plot showing original vs reconstructed sequence.

Requirements

```bash
pip install torch numpy matplotlib
```
Save as seq_autoencoder.py and run python seq_autoencoder.py.

```python
# seq_autoencoder.py
"""
Sequence Autoencoder (unsupervised) combining RNN (LSTM) and ANN (fully-connected).
- PyTorch implementation
- Synthetic dataset: noisy sine waves
- Train with reconstruction loss (MSE)
"""

import math
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import matplotlib.pyplot as plt
import os

# ---------- Repro ----------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# ---------- Synthetic dataset ----------
class SineSequenceDataset(Dataset):
    def __init__(self, n_series=2000, seq_len=50, noise_std=0.1):
        self.n_series = n_series
        self.seq_len = seq_len
        self.noise_std = noise_std
        self.data = self._generate()

    def _generate(self):
        out = []
        for i in range(self.n_series):
            freq = random.uniform(0.05, 0.25)        # frequency
            phase = random.uniform(0, 2 * math.pi)  # phase offset
            amp = random.uniform(0.7, 1.3)           # amplitude variation
            x = np.arange(self.seq_len)
            seq = amp * np.sin(2 * math.pi * freq * x + phase)
            seq += np.random.normal(0, self.noise_std, size=self.seq_len)
            out.append(seq.astype(np.float32))
        return np.stack(out)  # shape (n_series, seq_len)

    def __len__(self):
        return self.n_series

    def __getitem__(self, idx):
        # return as (seq_len, 1) for LSTM with input_size=1
        s = self.data[idx].reshape(self.seq_len, 1)
        return s, s  # input and target are the same (autoencoder)

# ---------- Model ----------
class SeqAutoencoder(nn.Module):
    def __init__(self,
                 input_size=1,
                 enc_hidden=64,
                 dec_hidden=64,
                 latent_dim=16,
                 enc_layers=1,
                 dec_layers=1):
        super().__init__()
        self.enc_hidden = enc_hidden
        self.dec_hidden = dec_hidden
        self.enc_layers = enc_layers
        self.dec_layers = dec_layers

        # Encoder RNN (LSTM)
        self.encoder = nn.LSTM(input_size=input_size,
                               hidden_size=enc_hidden,
                               num_layers=enc_layers,
                               batch_first=True,
                               bidirectional=False)

        # ANN (fully-connected) to create latent code from encoder final hidden state
        # We'll use the last hidden state (h_n) of shape (num_layers, batch, hidden)
        self.fc_enc = nn.Sequential(
            nn.Linear(enc_hidden, 128),
            nn.ReLU(),
            nn.Linear(128, latent_dim)
        )

        # Map latent back to decoder initial hidden state (ANN)
        self.fc_dec = nn.Sequential(
            nn.Linear(latent_dim, 128),
            nn.ReLU(),
            nn.Linear(128, dec_hidden * dec_layers)  # flatten into (num_layers * hidden)
        )

        # Decoder RNN (LSTM)
        self.decoder = nn.LSTM(input_size=input_size,
                               hidden_size=dec_hidden,
                               num_layers=dec_layers,
                               batch_first=True,
                               bidirectional=False)

        # Final output projection to original input size
        self.output_layer = nn.Linear(dec_hidden, input_size)

    def forward(self, x, teacher_forcing=False, target=None):
        # x: (batch, seq_len, input_size)
        batch_size = x.size(0)
        seq_len = x.size(1)

        # --- Encoder ---
        enc_out, (h_n, c_n) = self.encoder(x)  # h_n: (num_layers, batch, enc_hidden)
        # Use the top layer's last hidden state
        last_h = h_n[-1]  # (batch, enc_hidden)

        # ANN to latent
        latent = self.fc_enc(last_h)  # (batch, latent_dim)

        # ANN to initialize decoder hidden state
        dec_init = self.fc_dec(latent)  # (batch, dec_hidden * dec_layers)
        # reshape to (num_layers, batch, dec_hidden)
        dec_h0 = dec_init.view(self.dec_layers, batch_size, self.dec_hidden)
        # Initialize cell state to zeros (could also be a learned mapping)
        dec_c0 = torch.zeros_like(dec_h0)

        # --- Decoder ---
        # We'll perform decoding either with teacher forcing (feeding targets) or
        # autoregressively (feeding previous predicted output). For faster training, teacher forcing is helpful.
        outputs = []
        # initial input to decoder at t=0: zeros (or could be a learned start token)
        input_t = torch.zeros(batch_size, 1, x.size(2), device=x.device)  # (batch, 1, input_size)

        h, c = dec_h0, dec_c0
        if teacher_forcing and (target is not None):
            # decode using teacher forcing: feed all target time steps at once
            dec_out, _ = self.decoder(target, (h, c))  # (batch, seq_len, dec_hidden)
            preds = self.output_layer(dec_out)         # (batch, seq_len, input_size)
            return preds, latent
        else:
            # autoregressive decoding (step by step)
            for t in range(seq_len):
                dec_out, (h, c) = self.decoder(input_t, (h, c))  # dec_out: (batch, 1, dec_hidden)
                pred_t = self.output_layer(dec_out.squeeze(1)).unsqueeze(1)  # (batch,1,input_size)
                outputs.append(pred_t)
                input_t = pred_t  # feed predicted as next input
            preds = torch.cat(outputs, dim=1)  # (batch, seq_len, input_size)
            return preds, latent

# ---------- Training loop ----------
def train_model(device='cpu'):
    # Hyperparams
    seq_len = 50
    batch_size = 64
    n_epochs = 30
    lr = 1e-3

    # Data
    train_ds = SineSequenceDataset(n_series=2000, seq_len=seq_len, noise_std=0.12)
    val_ds = SineSequenceDataset(n_series=300, seq_len=seq_len, noise_std=0.12)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Model
    model = SeqAutoencoder(input_size=1, enc_hidden=64, dec_hidden=64,
                           latent_dim=16, enc_layers=1, dec_layers=1).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    best_val = float('inf')
    os.makedirs("output", exist_ok=True)

    for epoch in range(1, n_epochs + 1):
        model.train()
        train_loss = 0.0
        for xb, yb in train_loader:
            xb = xb.to(device)  # (batch, seq_len, 1)
            yb = yb.to(device)
            # Use teacher forcing during training for stability
            preds, latent = model(xb, teacher_forcing=True, target=xb)
            loss = criterion(preds, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            train_loss += loss.item() * xb.size(0)
        train_loss /= len(train_loader.dataset)

        # Validation (no teacher forcing, test autoregressive reconstruction)
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb = xb.to(device)
                yb = yb.to(device)
                preds, latent = model(xb, teacher_forcing=False)
                loss = criterion(preds, yb)
                val_loss += loss.item() * xb.size(0)
        val_loss /= len(val_loader.dataset)

        print(f"Epoch {epoch:02d}  Train Loss: {train_loss:.6f}  Val Loss: {val_loss:.6f}")

        # save best
        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), "output/seq_autoencoder_best.pt")

    print("Training completed. Best val loss:", best_val)
    return model, device

# ---------- Visualization ----------
def visualize_reconstruction(model, device='cpu'):
    model.eval()
    ds = SineSequenceDataset(n_series=10, seq_len=50, noise_std=0.12)
    x, _ = ds[0]
    x = torch.tensor(x).unsqueeze(0).to(device)  # (1, seq_len, 1)
    with torch.no_grad():
        preds, latent = model(x, teacher_forcing=False)
    x_np = x.cpu().numpy().squeeze()
    preds_np = preds.cpu().numpy().squeeze()
    plt.figure(figsize=(8,4))
    plt.plot(x_np, label='original', linewidth=2)
    plt.plot(preds_np, label='reconstructed', linewidth=1.5, linestyle='--')
    plt.legend()
    plt.title("Original vs Reconstructed Sequence")
    plt.tight_layout()
    plt.savefig("output/reconstruction.png", dpi=150)
    print("Saved output/reconstruction.png")
    plt.show()

# ---------- Main ----------
if __name__ == "__main__":
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print("Using device:", device)
    model, device = train_model(device=device)
    visualize_reconstruction(model, device=device)
```
Key design notes (short)
- Unsupervised objective: reconstruct the input sequence (MSE). No labels required.

- RNN (LSTM): handles time dependence — encoder compresses a sequence into a hidden state; decoder reconstructs sequence step-by-step.

- ANN (fully-connected): maps encoder's final hidden state → compact latent code and then maps latent → decoder initial state. This is where the "ANN + RNN" combination happens.

- Teacher forcing: used during training to stabilize learning (feed the true next value into decoder). At evaluation we run autoregressively to check real reconstruction ability.

- Latent: latent is a compact representation (vector) learned in an unsupervised manner — you can use it for clustering, anomaly detection, or downstream tasks.

### Next steps / experiments you might try
Increase latent_dim and inspect latent space (use t-SNE / PCA).

- Replace LSTM encoder/decoder with GRU or bidirectional encoder.

- Use a convolutional front-end (CNN) before the LSTM for multivariate sequences.

- Turn this into a Variational Autoencoder (VAE) for probabilistic latent modeling.

- Use real data (sensor logs, time-series, audio frames) instead of synthetic sine waves.

Want me to:

Convert this to TensorFlow/Keras?

Make a multivariate sequence example (multiple features)?

Add t-SNE visualization of the latent codes for clustering/anomaly detection?

Which one next?