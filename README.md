# Syndrome: a Bittensor subnet for drift-robust quantum error correction

> An open, verifiable competition to discover better quantum error-correction
> decoders, paying miners only for measurable progress over the state of the art.

## The problem

Quantum computers fail constantly. Error correction spreads one logical qubit
over many physical qubits and measures "syndromes", parity checks that reveal
errors. A **decoder** must turn each round of syndromes into a correction, and
how good the decoder is directly sets how useful the machine is.

The standard decoder (minimum-weight perfect matching, via PyMatching) is fast,
but it is only as good as its noise calibration. **Real hardware noise drifts**:
error rates move between calibrations, and different error channels drift
independently. A decoder tuned to yesterday's calibration silently loses
accuracy. Learned decoders can recover that loss (Google DeepMind's AlphaQubit
showed neural decoders beating matching on real hardware data), but building
them is expensive, closed and slow.

## The subnet

Syndrome turns decoder research into an open competition with an exact,
automatic referee.

| | |
|---|---|
| **Miners** | Publish ONNX decoder models (no server to run) |
| **Validators** | Simulate fresh error-correction experiments with [Stim](https://github.com/quantumlib/Stim), run every model, and score it against PyMatching |
| **Ground truth** | Exact: the validator simulated the errors, so it knows the right answer for every shot |
| **Product** | A continuously improving family of decoders, sized for real hardware budgets, plus a public benchmark |

### How a round works

1. **Commit.** A miner uploads `model.onnx` files and a manifest, then writes
   `syn1|<manifest_url>|<sha256>` to its on-chain commitment channel. The commit
   block timestamps the submission.
2. **Seed.** At each epoch boundary, the validator takes that block's **hash**
   as the random seed. Miners cannot know it in advance, and every validator
   derives *identical* test data, so validators reach consensus.
3. **Simulate under drift.** For each task, the validator draws hidden noise
   profiles (base error rate and four independent channel scales) and samples
   hundreds of thousands of shots. PyMatching always decodes with the stale,
   nominal calibration.
4. **Evaluate in pairs.** Every model sees exactly the same shots as PyMatching.
   An exact **McNemar test** on the shots where they disagree decides whether the
   model *really* beats the baseline (p < 0.001), not by luck.
5. **Score and pay** (see below), then set weights.

### Design choices that make it hard to game

| Attack | Defence |
|---|---|
| Memorise the test set | Test data comes from a future block hash and is drawn fresh every epoch |
| Overfit one noise model | Hidden noise drifts across a published range, with independent channel scales |
| Get paid for nothing | Paid only for a *statistically significant* improvement over PyMatching; slots with no progress are **burned** |
| Copy the leader's file | Byte-identical models count only for the earliest commit |
| Copy and tweak weights | Behavioural fingerprint: the set of shots where a model overrides PyMatching. ≥95% overlap with an earlier model counts as a copy |
| Flip-flop the title with noise | The champion keeps the title unless beaten by a 1-point margin |
| Ship malicious or unbounded code | Models are ONNX graphs, not code: whitelisted operators, fixed weights, no external data, 50 MB cap |
| Game wall-clock speed | Cost is **counted exactly** (multiply-accumulates per shot), so it is deterministic across validators and maps to FPGA/ASIC budgets |

### Residual design: build on the state of the art

Every model receives PyMatching's prediction as an extra input. A miner can
therefore always *match* the baseline, and is paid only for what it learns on
top. The reference miner learns *when matching is wrong*:

```
final_logit = flip_logit(detectors, pm) × (1 − 2·pm)
```

### Incentives

Emission is split equally across **slots**: each task × category.

| Category | Compute budget (MACs/shot) | Why it exists |
|---|---|---|
| `open` | d3: 2M · d5: 4M | best accuracy, GPU-class decoders |
| `lite` | d3: 20k · d5: 60k | small decoders sized for real-time hardware (FPGA/ASIC) |

In each slot, the champion takes 70%. The other eligible models share 30% in
proportion to their improvement, which keeps the long tail of researchers
engaged. With no eligible model, the slot's share is burned.

### Tasks (testnet MVP)

| Task | Code | Detectors | Hidden drift |
|---|---|---|---|
| `sc-d3` | rotated surface code, distance 3, 3 rounds | 24 | p ∈ [0.3%, 0.8%], channels ×0.5 to ×2 |
| `sc-d5` | rotated surface code, distance 5, 5 rounds | 120 | p ∈ [0.2%, 0.7%], channels ×0.5 to ×2 |

**Roadmap:** larger distances; correlated and leakage noise; evaluation on public
experimental syndrome datasets; and **decoder bounties**, where hardware teams pay
to add their own device's noise profile as a scored task and receive the winning
model.

## Results: local simulation

`python scripts/simulate.py` (numpy-trained reference MLPs, 300k evaluation shots per task):

| uid | miner | `sc-d3` result | outcome |
|---|---|---|---|
| 3 | residual MLP 256×256 (73k MACs) | **−8.2%** logical errors vs PyMatching (1798 wins / 867 losses) | `open` champion |
| 2 | residual MLP 48×48 (3.8k MACs) | **−5.3%** logical errors | `lite` champion, share of `open` |
| 1 | PyMatching clone | 0% | not paid |
| 4 | byte copy of uid 3 | identical | rejected: duplicate |
| 5 | uid 3 with tweaked weights | identical | rejected: 99.9% fingerprint overlap |
| 6 | model with forbidden operator | n/a | rejected by guard |

On `sc-d5`, the simple MLPs do **not** beat PyMatching, so those slots burn.
That is intended: distance 5 needs better architectures (convolutional,
recurrent, transformer), and that is exactly the research the subnet pays for.

## Quick start

```bash
pip install -r requirements.txt
python -m pytest -q                     # unit and end-to-end tests
python scripts/simulate.py --quick      # full local subnet: 6 miners, 2 epochs, ~1 min
python scripts/simulate.py              # same, with properly trained models
```

Train a decoder and check which categories it qualifies for:

```bash
python scripts/train.py --task sc-d3 --hidden 64 64 --out runs/d3-lite.onnx
```

### On a Bittensor network (SDK v11+)

```bash
pip install "bittensor>=11"
# Miner: upload the .onnx files and the manifest, then commit
python neurons/miner.py --model sc-d3=https://<host>/d3.onnx:runs/d3-lite.onnx \
  --manifest-out runs/manifest.json --manifest-url https://<host>/manifest.json \
  --netuid <NETUID> --network test --wallet.name miner --wallet.hotkey default
# Validator
python neurons/validator.py --netuid <NETUID> --network test \
  --wallet.name validator --wallet.hotkey default
```

The chain adapter (`syndrome/chain.py`) is written against SDK v11's
`SetChannelCommitment`, `read("channel_commitment")` and `bt.set_weights`. It has
**not yet been run against a live testnet**; that is the next milestone.

## Layout

```
syndrome/
  tasks.py      codes, hidden-drift noise model, compute budgets, reference decoder
  data.py       block-hash seeds and deterministic Stim sampling
  guard.py      static ONNX checks and exact MAC counting
  evaluate.py   paired evaluation and McNemar significance test
  scoring.py    copy defence, champions, slots, weights, burn
  protocol.py   commitment format, manifests, downloads
  epoch.py      one validator epoch (shared by validator and simulation)
  models.py     reference residual-MLP trainer (numpy) and ONNX export
  chain.py      Bittensor SDK adapter
neurons/        miner.py, validator.py
scripts/        train.py, simulate.py
docs/           PROPOSAL.md (hackathon checkpoint #1)
```
