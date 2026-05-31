# Artificial After All: 256 unique characters, each a sovereign smart contract generated through AI inference on the Ethereum blockchain

![Artificial After All](artificial-variety.png)

> *A compressed neural network embedded in the World Computer.*

Artificial After All is a collection of 256 autonomous artworks. Each one is its own sovereign smart contract on Ethereum, a self-contained computational and economic object that owns its image, its ownership, and its marketplace. Every piece runs itself.

Inside each contract is a small compressed neural network whose weights are embedded directly in Ethereum bytecode. Calling the contract makes the EVM run the network from the piece's immutable seed and return its image, always recomputed. The artwork is the model.

This repository contains the parent factory, the per-piece contract, the official images of all 256 Artificials, the addresses where they live, and a description of how the model inside each piece was trained.

![All 256 Artificials](artificials.png)

## Some Questions

**What is an Artificial?**

A smart contract that draws itself. Call `artificial()` on it and the EVM runs a tiny neural network from the contract's immutable seed and hands back 1024 bytes — a 32×32 grayscale image. Same seed, same image, every time. The image is recomputed on every call.

**Why is each piece its own contract?**

Because the artwork *is* the contract. Each Artificial tracks its own owner, runs its own marketplace, escrows its own sale proceeds, and contains the full neural network that produces its image. Everything a piece needs to exist and to transact is inside its own bytecode, immutably.

This is what gives the work its specific kind of permanence. As long as Ethereum runs, an Artificial runs. The piece governs itself.

**How much do they cost?**

At launch, all 256 Artificials were minted at **0.128 ETH** each. Pieces now trade peer-to-peer through the marketplace built into each contract. The current price for any given piece is whatever `currentOffer()` returns. Explore the live collection at **[artificial.han.io](https://artificial.han.io)**.

**How were they made?**

A small generative adversarial network was trained locally on a publicly available dataset, then quantized to 8-bit integers, folded, Huffman-compressed, and embedded into the contract bytecode. The Solidity inference engine runs the same fixed-point arithmetic the model was trained against, so the onchain output matches the model's intended output pixel for pixel. See [`TRAINING.md`](TRAINING.md) for the method, the gotchas, and the actual code.

The trained model is included in this repo: the final compressed weight bytes are inline in `Artificial.sol`'s `WeightData` library, the int8 pre-compression weights are in [`weights/weights.json`](weights/weights.json), and the PyTorch checkpoint after QAT + BatchNorm folding is in [`weights/generator_folded.pt`](weights/generator_folded.pt). The training dataset is the only thing not here.

**Are they all the same?**

No. Each child contract carries the same compressed model but a different `seed`. Different seed, different latent vector, different image.

## How to Use the Artificial Contracts

Parent factory on Ethereum mainnet:

```
0xa7a3022249415e25752C4cF8696c2418DEfdF2Db
```

The full list of 256 child addresses is in [`artificials.txt`](artificials.txt). Individual PNG renders are in [`images/`](images/). ABIs are in [`abi/`](abi/) — [`Artificial.json`](abi/Artificial.json) and [`ArtificialAfterAll.json`](abi/ArtificialAfterAll.json). They work directly with `ethers`, `web3.py`, `viem`, `cast`, or anything that speaks Ethereum.

### Reading a piece

Every Artificial exposes the same read functions:

- **`artificial() → bytes`** — Runs the model on chain. Returns 1024 raw 8-bit grayscale pixel bytes (32×32, no PNG or BMP header — just the bitmap data). Anyone can call.
- **`artificialHTML() → string`** — A self-contained HTML data URI that renders the piece in any browser. The viewable counterpart to `artificial()`.
- **`seed() → uint256`** — The piece's immutable seed. Determines the image.
- **`owner() → address`** — Current owner.
- **`currentOffer() → (bool, uint256)`** — Is it listed for sale, and at what price (wei).
- **`parent() → address`** — The factory that deployed it.
- **`pendingWithdrawals(address) → uint256`** — Look up an address's escrowed sale proceeds.

### The built-in marketplace

Each Artificial contains its own marketplace. The piece itself handles every step — listing, transfer, sale, escrow, withdrawal — through functions on its own contract.

**Listing.** If you own a piece, call `listForSale(uint256 priceWei)` to open a sale at any price you choose. Emits `ListedForSale`. The listing lives on the piece itself — there is no external order book to post to.

**Canceling.** Call `cancelFromSale()` to pull a listing. The piece stays yours. Emits `SaleCanceled`.

**Buying.** Anyone can call `buyNow()` with `msg.value` equal to whatever `currentOffer()` returns. Ownership transfers atomically. The seller's proceeds are escrowed inside the piece rather than pushed directly to them — this is the standard pull-based withdrawal pattern, immune to reentrancy and immune to broken receivers. Emits `SaleCompleted`.

**Withdrawing proceeds.** As a seller, call `withdraw()` on the piece to claim the escrowed funds. Your balance is also visible via `pendingWithdrawals(yourAddress)`. Emits `Withdrawn`.

**Transferring / gifting.** Call `transferOwnership(address to)` to send the piece to someone else with no money changing hands. If the piece was listed, the listing is atomically canceled. Emits `OwnershipTransferred`.

**Running the model yourself.** `artificial()` is a `view` function — anyone can call it for free at any time, including non-owners, to read the image straight from the contract.

That's the whole surface. No external dependency at any step.

### The parent factory

The factory's only job is to mint new Artificials and act as a registry:

- **`createArtificial() payable`** — Mint a new piece, paying `thisMuch` wei. The first `thisForArtist` mints are free and only the artist can call.
- **`collect()`** — Artist-only: forward the factory's accumulated mint proceeds to the artist's wallet.
- **`isArtificial(address) → bool`** — Was this address deployed by the factory? Useful for verifying a piece is canonical.
- **`thisMany() → uint256`** — Total supply (256).
- **`thisMuch() → uint256`** — Mint price in wei.
- **`thisForArtist() → uint256`** — Artist reserve count (64).
- **`artist() → address`** — The artist's address.

After mint-out, the factory has no power over the children. They were deployed; they belong to themselves.

## Verifying the Artificials are 100% Authentic and Legit Artificials™

Verification is built in. Every image in [`images/`](images/) is a PNG wrapper around the exact 1024 raw pixel bytes that the corresponding contract returns. If you strip the wrapper, the two should be byte-identical.

```bash
# 1. pull the 1024 raw pixel bytes the contract returns
export PIECE=0xbDF5A7F5e5AE18eE580139297C63a89fc1d18B5f
cast call $PIECE "artificial()(bytes)" --rpc-url https://ethereum-rpc.publicnode.com \
  | sed 's/^0x//' | xxd -r -p > onchain.raw

# 2. extract the 1024 raw pixel bytes from the PNG in this repo
python3 -c "from PIL import Image; \
  open('image.raw','wb').write(Image.open('images/'+'$PIECE'+'.png').tobytes())"

# 3. they must be byte-identical
cmp onchain.raw image.raw && echo "match"
```

The parent factory's source is verified on [Etherscan](https://etherscan.io/address/0xa7a3022249415e25752C4cF8696c2418DEfdF2Db#code), and so is every child Artificial. The artist's address is `0x9d61dF64ad9d952A363c2aaDf678F33bA66E2a6f` ([han.eth](https://han.io)).

## Repository contents

| | |
|---|---|
| [`artificials.png`](artificials.png) | The canonical composite of all 256 Artificials. |
| [`artificial-variety.png`](artificial-variety.png) | Sample strip. |
| [`artificials.txt`](artificials.txt) | Every child contract address in deployment order. |
| [`images/`](images/) | 256 individual PNG renders. |
| [`contracts/`](contracts/) | Solidity source: `Artificial.sol`, `ArtificialAfterAll.sol`. |
| [`abi/`](abi/) | Contract ABIs (`Artificial.json`, `ArtificialAfterAll.json`) for wallets and libraries. |
| [`weights/`](weights/) | The trained model: `generator_folded.pt` (PyTorch) and `weights.json` (int8 pre-compression). |
| [`TRAINING.md`](TRAINING.md) | How the model was trained — architecture, training, export, compression, verification, deploy. Scripts and steps. |

## License

[MIT](LICENSE) for the code. The deployed Artificial After All collection — the 256 contracts on mainnet and the specific weights they carry — is the artist's work and is not licensed for derivative deployment. Anyone may read from the contracts; anyone may use this code to make their own on-chain neural artwork.

— [han.eth](https://han.io) · [artificial.han.io](https://artificial.han.io)

> *The medium is the message.*
