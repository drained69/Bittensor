# Syndrome: Project Proposal

**Track 1: Build a Subnet** · 2026 Bittensor Global Hackathon · Checkpoint #1

## One line

Syndrome is a Bittensor subnet that runs an open, verifiable competition to
discover quantum error-correction decoders that beat the best open-source
matching decoder. Miners are paid only for statistically proven improvement.

## Problem

Every useful quantum computer needs error correction. Many physical qubits
encode one logical qubit, and a **decoder** reads the syndrome measurements and
works out which errors occurred. Decoder accuracy directly sets the logical
error rate, which decides whether the machine is useful.

The workhorse decoder, minimum-weight perfect matching (PyMatching), is fast but
structurally limited: it cannot represent faults that trigger many checks at
once. Learned decoders can. DeepMind's AlphaQubit (Nature, 2024) beat matching
on Google's hardware data. But this research is centralised, expensive and
closed, and there is no open, continuously updated market for better decoders.

## Solution

A subnet where the referee is exact physics simulation:

- **Validators** use Stim (Google's open-source stabiliser simulator) to generate
  fresh surface-code experiments under hidden, drifting noise. Because they ran
  the simulation, they know the true answer for every shot.
- **Miners** submit decoder models as ONNX files, committed on-chain by hash.
  There is no server to run.
- Every model is scored **paired against correlated PyMatching** on identical
  shots, with an exact McNemar significance test.

We chose the reference carefully. Our measurements show calibration drift costs
matching less than 1%, while correlated matching removes 14% of standard
matching's errors at distance 5. So we compare against the *strongest*
open-source matcher, and any reward reflects structure that matching cannot
learn.

## Incentive mechanism

| Element | Design |
|---|---|
| Unpredictable, consensus-safe tests | Seed = hash of the epoch-boundary block. Miners can't predict it; every validator derives identical data |
| Real progress only | A model must beat the reference with p < 0.001. Otherwise it earns nothing |
| No progress, no emission | A slot with no eligible model burns its share, via the subnet owner's uid |
| Residual design | Models receive the reference's prediction as an input. They build on the state of the art and are paid only for what they add |
| Robustness, not overfitting | Hidden noise drifts across published ranges with independent channel scales |
| Hardware-relevant categories | `open` (best accuracy) and `lite` (small compute budget). Cost is exact multiply-accumulates per shot, counted from the ONNX graph, so it is deterministic and maps to FPGA/ASIC budgets |
| Stable leadership | The champion keeps the title unless beaten by 1 percentage point of error reduction |
| Fair share for the tail | Champion 70%. Other eligible models share 30% by improvement |
| Copy defence | Byte-identical files: earliest commit wins. Behavioural fingerprint: the set of shots where a model overrides the reference. ≥95% overlap counts as a copy |
| Safe execution | ONNX only: operator whitelist, fixed weights, no external data, size cap |

## Evidence it works (local simulation, already built)

| Miner | Distance-3 result vs correlated PyMatching | Outcome |
|---|---|---|
| Residual MLP, 73k MACs | −7.1% / −7.7% logical errors over two epochs (p < 10⁻⁴⁰) | `open` champion |
| Residual MLP, 3.8k MACs | −5.2% / −5.1% (p < 10⁻²²) | `lite` champion |
| Reference clone | 0% | not paid |
| Byte copy, tweaked-weights copy, forbidden operator | n/a | all rejected |

On distance 5, neither simple MLPs nor our CPU-trained 3D CNN beat correlated
matching (the CNN reaches parity), so those slots burn. That is the frontier the
market exists to push.

The full subnet also **runs on a real Bittensor chain** (official local subtensor
image): subnet creation, registration, staking, on-chain commitments, validator
weights. The chain's incentive matched the validator's weights exactly (burn
0.500, lite champion 0.325, open champion 0.175, clone, copycat and cheater 0).

## Why Bittensor

Decoder discovery is an open-ended machine-learning search with an **objective,
cheap, exact score**, the ideal shape for a decentralised incentive market.
Miners bring GPUs and ideas (convolutional, recurrent and transformer decoders,
distillation for the `lite` budget). Validators need only a CPU. Every result is
reproducible from the block hash.

## Market and go-to-market

- **Users:** quantum hardware teams (superconducting, neutral-atom, trapped-ion),
  QEC researchers, and FPGA/ASIC decoder designers.
- **Value:** better decoders lower logical error rates without new hardware.
  `lite` produces models sized for real-time deployment.
- **Path to revenue:** (1) a public benchmark and leaderboard for credibility;
  (2) **decoder bounties**, where a hardware team pays to add its own code and
  noise profile as a scored task and receives the winning models; (3) licensing
  or support for production deployments.

## Build plan

| Phase | Deliverable |
|---|---|
| Now (Dec 8) | Complete codebase: tasks with hidden drift, paired McNemar evaluation, ONNX guard with exact MAC counting, scoring (copy defence, champions, burn), SDK v11 chain adapter, miner and validator, public leaderboard, local simulation, headroom study, Docker, deployment guide, 24 tests (incl. security regressions) |
| Also done (Dec 8) | On-chain run on a local Bittensor chain, 3D-CNN reference miner, demo video, pitch deck |
| Checkpoint #2 (Dec 22) | Testnet: subnet registered, 3 validators and ~10 miners, live leaderboard |
| Phase 4 (Jan 3 to 11) | GPU-trained convolutional miner to beat correlated matching at d5, d7 task |

## Risks and how we handle them

- **Simulation ≠ hardware.** Hidden drift now; public experimental syndrome data
  and customer noise profiles on the roadmap.
- **Real-time decoding needs microsecond latency on-device.** The subnet
  discovers and trains decoders; the `lite` budget keeps winners small enough to
  port to that hardware.
- **Neural decoders scale poorly to large codes.** That is exactly the open
  problem the market rewards, and d5 is already the frontier.
