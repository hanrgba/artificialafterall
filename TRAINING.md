# Training

How the neural network inside every Artificial was made, with the code patterns that matter at each step.

The training dataset is not in this repo. Everything else is:

- [`contracts/Artificial.sol`](contracts/Artificial.sol)'s `WeightData` library — the final Huffman-compressed weight bytes, the exact same bytes embedded in every Artificial deployed at parent `0xa7a3022249415e25752C4cF8696c2418DEfdF2Db`.
- [`weights/weights.json`](weights/weights.json) — the int8 weights right before compression (per-layer scales, packed uint256 slots, metadata).
- [`weights/generator_folded.pt`](weights/generator_folded.pt) — the trained PyTorch checkpoint after QAT and BatchNorm folding. Load it with `torch.load(...)` and run inference yourself.

The snippets below are **reference patterns**, not a turn-key pipeline. Bring your own dataset, your own training loop, and your own model. The shape of the work and the non-obvious decisions are documented below.

Packages used along the way:

```bash
pip install torch pillow numpy eth-hash[pycryptodome]
```

(`torch` for training, `pillow` for image I/O, `eth-hash` for an Ethereum-correct `keccak256` in the verification step — not `hashlib.sha3_256`, which is SHA-3 with different padding.)

---

## 1. Architecture

A small DCGAN-style generator. Around 15K INT8 parameters when quantized. Latent vector → dense → 3 transposed convolutions → 32×32 grayscale.

```python
import torch.nn as nn

LATENT_DIM  = 32
G_CHANNELS  = [16, 16, 8, 8]   # dense → conv1 → conv2 → conv3

class Generator(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(LATENT_DIM, G_CHANNELS[0] * 4 * 4)
        self.conv_blocks = nn.Sequential(
            nn.ConvTranspose2d(G_CHANNELS[0], G_CHANNELS[1], 4, 2, 1),   # 4×4 → 8×8
            nn.BatchNorm2d(G_CHANNELS[1]), nn.ReLU(True),
            nn.ConvTranspose2d(G_CHANNELS[1], G_CHANNELS[2], 4, 2, 1),   # 8×8 → 16×16
            nn.BatchNorm2d(G_CHANNELS[2]), nn.ReLU(True),
            nn.ConvTranspose2d(G_CHANNELS[2], G_CHANNELS[3], 4, 2, 1),   # 16×16 → 32×32
            nn.BatchNorm2d(G_CHANNELS[3]), nn.ReLU(True),
        )
        self.output = nn.Sequential(nn.Conv2d(G_CHANNELS[3], 1, 1, 1, 0), nn.Tanh())

    def forward(self, z):
        x = self.fc(z).view(-1, G_CHANNELS[0], 4, 4)
        return self.output(self.conv_blocks(x))
```

The discriminator is a standard DCGAN discriminator with spectral normalization. Implement it however you like — its architecture doesn't end up on chain.

---

## 2. Train

Two phases.

**The non-obvious detail**: the latent input distribution at training time must match what the contract feeds the network at inference time. The contract derives latents from `keccak(seed)` which gives uniform `int8` values in `[-128, 127]`. **Train with `randint(-128, 128)`, not `randn`.** A 40-90× magnitude mismatch between training and inference is the single biggest source of "looks good in Python, looks wrong on chain" bugs.

```python
import torch
import torch.optim as optim

BATCH_SIZE  = 128
NUM_EPOCHS  = 2000
QAT_EPOCHS  = 500
N_CRITIC    = 5
LAMBDA_GP   = 10.0

G = Generator()
D = Discriminator()   # your own DCGAN-style discriminator with spectral_norm
opt_g = optim.Adam(G.parameters(), lr=2e-4, betas=(0.5, 0.999))
opt_d = optim.Adam(D.parameters(), lr=2e-4, betas=(0.5, 0.999))

def sample_latent(n):
    # Critical: uniform int8 distribution, not randn
    return torch.randint(-128, 128, (n, LATENT_DIM)).float()

# ── Phase 1: float training (WGAN-GP) ──
for epoch in range(NUM_EPOCHS):
    for real in dataloader:
        for _ in range(N_CRITIC):
            fake = G(sample_latent(BATCH_SIZE)).detach()
            gp   = gradient_penalty(D, real, fake)   # standard WGAN-GP penalty
            d_loss = D(fake).mean() - D(real).mean() + LAMBDA_GP * gp
            opt_d.zero_grad(); d_loss.backward(); opt_d.step()

        g_loss = -D(G(sample_latent(BATCH_SIZE))).mean()
        opt_g.zero_grad(); g_loss.backward(); opt_g.step()

# ── Phase 2: quantization-aware training ──
torch.ao.quantization.prepare_qat(G, inplace=True)
opt_g = optim.Adam(G.parameters(), lr=5e-5)
for epoch in range(QAT_EPOCHS):
    # Same training loop. With QAT enabled, every forward pass simulates
    # the INT8 quantization the model will run under on chain. The model
    # learns to compensate.
    ...
```

After QAT, fold each `BatchNorm` into the preceding convolution by merging `(weight, bias)` into adjusted conv weights — standard BN-fold math. Verify `MSE(G(z), G_folded(z)) == 0` against the pre-fold model; if it isn't exactly zero, the fold is wrong.

Recommended extras for a small dataset: EMA over generator weights (decay 0.9995), DiffAugment on the discriminator inputs.

---

## 3. Export — separate weight and bias scales

The export step turns the trained model into Solidity-ready bytes. **This is where the obvious approach silently breaks the model:**

```python
# DO NOT do this — bias dominates the scale, weights round to ~0
scale = max(weight.abs().max(), bias.abs().max()) / 127
weight_int8 = (weight / scale).round().clamp(-127, 127).to(torch.int8)
bias_int8   = (bias   / scale).round().clamp(-127, 127).to(torch.int8)
```

When the bias is much larger than the weights, the shared scale gets dominated by the bias, the weights get scaled to near-zero, and a huge fraction of weight slots **round to zero**. In the original run, 170 of 256 weight slots became all zeros — every seed then produced the same image.

Fix: separate scales. The bias is pre-scaled so the contract's accumulator math still works out:

```python
# DO this
w_scale = weight.abs().max() / 127
weight_int8 = (weight / w_scale).round().clamp(-127, 127).to(torch.int8)
bias_int8   = (bias / (w_scale * 128)).round().clamp(-127, 127).to(torch.int8)
# store w_scale alongside the weights so the contract can reconstruct
```

Pack the int8 weight tensors into uint256 words and emit them as `bytes` constants per layer in a Solidity library that `Artificial.sol` consumes.

---

## 4. Compress with Huffman

The packed int8 weight blob doesn't quite fit in 24 KB alongside the inference engine and the marketplace. A canonical Huffman code over the byte values knocks it down to roughly 60–70% of its raw size — the difference between fitting and not fitting.

The approach: collect the frequency of every byte across all weight tensors, build a canonical Huffman code, store a small `(code_length, first_code_at_length, symbol_offset)` table in the contract, and emit the encoded bit-packed payload as a single `bytes` constant. The on-chain decoder consumes the bit stream symbol-by-symbol during inference.

There are many off-the-shelf implementations of canonical Huffman. Use one (or write one — it's ~50 lines). The output is two things the contract needs:

- The encoded payload (the bit-packed compressed weight bytes)
- The decode table (~256 bytes covering the small alphabet)

Both live as Solidity constants in the deployed contract.

---

## 5. Verify in Python before deploy

The contract's inference is implemented in EVM assembly with fixed-point integer arithmetic. To prove the on-chain output matches the model, write a pure-Python reimplementation using arbitrary-precision ints (Python's native `int`) and check that Python and Solidity produce byte-identical pixels for the same seed.

```python
from eth_hash.auto import keccak  # Ethereum's keccak256 (NOT hashlib.sha3_256)

INT256_MAX  = (1 << 255) - 1
UINT256_MAX = (1 << 256) - 1

def to_int256(v):
    v &= UINT256_MAX
    return v - (1 << 256) if v > INT256_MAX else v

def latent_from_seed(seed: int) -> list[int]:
    """Replicate the contract: latent = signed bytes of keccak(seed)."""
    h = keccak(seed.to_bytes(32, "big"))
    return [b if b < 128 else b - 256 for b in h[:LATENT_DIM]]

def matmul_int8(x, weights, in_dim, out_dim):
    """Same accumulator loop the Solidity matmul runs."""
    out = [0] * out_dim
    for o in range(out_dim):
        acc = 0
        for i in range(in_dim):
            acc += x[i] * weights[o * in_dim + i]
        out[o] = to_int256(acc)
    return out

def generate(seed: int, weights, w_scale, bias) -> list[int]:
    z = latent_from_seed(seed)
    # forward pass: dense → transposed convs → final 1×1 conv,
    # all in int with separate weight/bias scaling
    # ...
    # normalize to grayscale: dynamic meanAbs → 1024 bytes
    return pixels
```

Then call the contract with the same seed and assert byte equality:

```python
sim   = generate(seed, weights, w_scale, bias)
chain = list(call_contract(piece_addr, "artificial()"))  # ethers/web3/cast call
assert sim == chain, f"mismatch at seed {seed}"
```

Run across hundreds of seeds. If even one pixel differs, your Python and Solidity disagree — fix the Solidity engine to match the Python, not the other way around. The contract is immutable after deploy; a wrong-by-one-pixel deploy is permanent.

---

## 6. Deploy

Compile and deploy with Foundry:

```bash
forge build
```

```bash
# Deploy the parent factory (no constructor args — artist = msg.sender)
forge create contracts/ArtificialAfterAll.sol:ArtificialAfterAll \
  --rpc-url $RPC_URL \
  --private-key $PRIVATE_KEY
```

Then the artist mints children one by one:

```bash
PARENT=0x<your deployed parent address>

# Mint the first artist-reserve pieces (free, only the deploying artist can call)
cast send $PARENT "createArtificial()" --rpc-url $RPC_URL --private-key $PRIVATE_KEY

# After the artist reserve, anyone can mint at the price baked into the contract
cast send $PARENT "createArtificial()" --value $(cast call $PARENT "thisMuch()(uint256)") \
  --rpc-url $RPC_URL --private-key $BUYER_KEY
```

Each `createArtificial()` deploys a fresh `Artificial` child contract carrying the embedded model + a unique seed. The new child's address is in the transaction receipt's events.

After mint-out, the parent has no power over the children. They are sovereign.

---

## Why these specific steps

- **Match latent distribution between training and inference.** The single biggest source of "looks good in Python, looks wrong on chain" bugs.
- **QAT, not post-training quantization.** The model learns to compensate for INT8 noise. Quantizing an FP32-trained model afterwards loses meaningful quality.
- **Separate weight/bias scales.** Two lines of code that prevent the silent disaster above.
- **Verify byte equivalence before deploy.** The contract is immutable. If the math doesn't match exactly, the wrong artwork ships permanently.

That's the method. Make your model, train it, compress it, embed it, deploy it.
