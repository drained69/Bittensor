# Syndrome: a Bittensor subnet for quantum error-correction decoders

> An open, verifiable competition to discover quantum error-correction decoders
> that beat the best open-source matching decoder, paying miners only for
> statistically proven progress.

## The problem

Quantum computers fail constantly. Error correction spreads one logical qubit
over many physical qubits and measures "syndromes", parity checks that reveal
errors. A **decoder** must turn each round of syndromes into a correction, and
its accuracy directly sets the logical error rate, which decides whether the
machine is useful.

The workhorse decoder is minimum-weight perfect matching (PyMatching). It is
fast, but matching **cannot represent errors that trigger many checks at once**
(correlated faults, such as Y errors and hook errors). Learned decoders can
capture that structure: Google DeepMind's AlphaQubit beat matching on real
hardware data. That research is centralised, expensive and closed.

We measured where the headroom actually is on our tasks (`scripts/headroom.py`,
640k shots per task, identical shots for every decoder):

| task | standard matching | + perfect calibration | **correlated matching (our reference)** | correlated + perfect calibration |
|---|---|---|---|---|
| d3 | 3.86% | 3.79% | **3.87%** | 3.72% |
| d5 | 2.75% | 2.77% | **2.35%** | 2.34% |

Two lessons shaped the design:

1. **Calibration drift barely hurts matching.** Even a perfect calibration buys
   at most 0.6% on the reference. So the reference is never handicapped. Hidden
   drift exists to stop miners overfitting one noise model, not to make the
   baseline look bad.
2. **The reference is correlated PyMatching**, the strongest open-source matching
   decoder (−14% errors vs standard matching at d5). Beating it means a miner
   learned structure matching cannot represent.

## The subnet

Syndrome turns decoder research into an open competition with an exact,
automatic referee.

| | |
|---|---|
| **Miners** | Publish ONNX decoder models (no server to run) |
| **Validators** | Simulate fresh error-correction experiments with [Stim](https://github.com/quantumlib/Stim), run every model, and score it against correlated PyMatching |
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
   hundreds of thousands of shots. The reference (correlated PyMatching) decodes
   with the nominal calibration.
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
| Hide compute by reshaping | A MatMul is charged once per row it is applied to, so a `[batch, k, n]` reshape costs k times as much |
| Make validators fetch local or internal URLs | Validators accept `https://` only (local demos opt in to `http`/`file` explicitly) |
| Poison the cache with a rival's hash | Downloads are stored only after their hash matches; a bad model skips that task only |

### Residual design: build on the state of the art

Every model receives the reference decoder's prediction as an extra input. A miner can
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

**Roadmap:** larger distances; leakage and crosstalk noise; evaluation on public
experimental syndrome datasets; and **decoder bounties**, where hardware teams pay
to add their own device's noise profile as a scored task and receive the winning
model.

## Results: local simulation

`python scripts/simulate.py`: six miners, two epochs, numpy-trained reference
MLPs, 300k evaluation shots per task, scored against **correlated** PyMatching.
Epoch 1 / epoch 2 on fresh, independent test data:

| uid | miner | `sc-d3` vs reference | outcome |
|---|---|---|---|
| 3 | residual MLP 256×256 (73k MACs) | **−7.1% / −7.7%** logical errors (p < 10⁻⁴⁰ both epochs) | `open` champion |
| 2 | residual MLP 48×48 (3.8k MACs) | **−5.2% / −5.1%** (p < 10⁻²²) | `lite` champion, share of `open` |
| 1 | reference clone | 0% | not paid |
| 4 | byte copy of uid 3 | identical | rejected: duplicate |
| 5 | uid 3 with tweaked weights | identical | rejected: 99.9% fingerprint overlap |
| 6 | model with forbidden operator | n/a | rejected by guard |

On `sc-d5`, simple MLPs do **not** beat correlated matching, and neither does
our 3D-CNN reference miner (`scripts/train_cnn.py`: 240k parameters, 4M shots,
about 25 minutes on 4 CPU cores, −0.35% and not significant, so parity). Those
slots burn (50% of emission in this run). That is intended: d5 is the frontier task, it
needs convolutional, recurrent or transformer decoders, and that is exactly the
research the subnet pays for.

## Results: running on a real Bittensor chain

`scripts/localnet_demo.py` deploys Syndrome on a local subtensor node (the
official `subtensor-localnet` Docker image) with the same tools a testnet
deployment uses: disk wallets, subnet creation, registration, staking,
`neurons/miner.py` writing on-chain commitments, and `neurons/validator.py`
downloading models over HTTP, scoring them and setting weights. The chain's own
epoch then computes incentive:

| uid | wallet | on-chain incentive |
|---|---|---|
| 0 | owner (burn: no progress on `sc-d5`) | 0.500 |
| 3 | miner-lite (`sc-d3/lite` champion, −4.2% errors) | 0.325 |
| 4 | miner-open (`sc-d3/open` champion, −6.8% errors) | 0.175 |
| 2, 5, 6 | reference clone, copycat, cheater | 0 |

On-chain incentive matches the validator's weights exactly. The chain adapter
supports both commitment systems: per-channel commitments (current runtimes)
and the legacy single commitment slot (older runtimes, such as the July 2026
localnet image).

The validator publishes the results as a self-contained leaderboard
(`runs/simulation/leaderboard.html` after a simulation).

## Demo

- **Video:** [`docs/demo/syndrome-demo.mp4`](docs/demo/syndrome-demo.mp4), 80 seconds, built from the
  real output of the on-chain run (`scripts/make_demo_video.py`).
- **Submission checklist:** [`docs/SUBMISSION.md`](docs/SUBMISSION.md).

## Quick start

```bash
pip install -r requirements.txt pytest
python -m pytest -q                     # 24 unit, chain-adapter, security and end-to-end tests
python scripts/headroom.py              # reproduce the headroom table above
python scripts/simulate.py --quick      # full local subnet: 6 miners, 2 epochs, ~1 min
python scripts/simulate.py              # same, with properly trained models
python scripts/localnet_demo.py         # deploy on a local Bittensor chain (see docs/DEPLOY.md)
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

Full step-by-step testnet guide (wallets, subnet creation, validator, miners,
Docker): [`docs/DEPLOY.md`](docs/DEPLOY.md).

The chain adapter (`syndrome/chain.py`) uses SDK v11's `SetChannelCommitment`,
`read("channel_commitment")`, `block_info` and `bt.set_weights`. Its tests run
against the SDK's real intent classes with a fake network client. It has **not
yet been run against the live testnet**; that is the Checkpoint #2 milestone.

## Originality and licence

All code in this repository was written during the 2026 Bittensor Global
Hackathon; it is not based on an earlier project. It builds on open-source
libraries: Stim (circuit simulation), PyMatching (the reference decoder), ONNX
and onnxruntime, PyTorch (CNN training only) and the Bittensor SDK.
Released under the MIT licence (`LICENSE`).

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
  cnn.py        reference 3D-CNN decoder (PyTorch) with hand-built ONNX export
  leaderboard.py  self-contained HTML leaderboard from validator reports
  chain.py      Bittensor SDK adapter (v11)
neurons/        miner.py, validator.py
scripts/        train.py, train_cnn.py, simulate.py, headroom.py, localnet_demo.py, make_demo_video.py
docs/           PROPOSAL.md (checkpoint #1), DEPLOY.md (testnet guide), SUBMISSION.md, demo/
Dockerfile      validator/miner image
```
