# Syndrome: Project Proposal

**Track 1: Build a Subnet** · 2026 Bittensor Global Hackathon · Checkpoint #1

## One line

Syndrome is a Bittensor subnet that runs an open, verifiable competition to
discover quantum error-correction decoders that stay accurate as hardware noise
drifts. Miners are paid only for statistically proven improvement over the
industry-standard decoder.

## Problem

Every useful quantum computer needs error correction. Many physical qubits
encode one logical qubit, and a **decoder** reads the syndrome measurements and
works out which errors occurred. Decoder accuracy directly sets logical error
rates, which decide whether the machine is useful.

The standard decoder, minimum-weight perfect matching (PyMatching), relies on a
noise calibration. Real device noise **drifts** between calibrations, and its
error channels drift independently, so the calibration goes stale and accuracy
quietly drops. Learned decoders can recover this: DeepMind's AlphaQubit (Nature,
2024) beat matching on Google's hardware data. But this research is centralised,
expensive and closed.

## Solution

A subnet where the referee is exact physics simulation:

- **Validators** use Stim (Google's open-source stabiliser simulator) to generate
  fresh surface-code experiments under hidden, drifting noise. Because they ran
  the simulation, they know the true answer for every shot.
- **Miners** submit decoder models as ONNX files (no server to run), committed
  on-chain by hash.
- Every model is scored **paired against PyMatching** on identical shots, with
  an exact McNemar significance test.

## Incentive mechanism

| Element | Design |
|---|---|
| Unpredictable, consensus-safe tests | Seed = hash of the epoch-boundary block. Miners can't predict it; every validator derives identical data |
| Real progress only | A model must beat PyMatching with p < 0.001. Otherwise it earns nothing |
| No progress, no emission | A slot with no eligible model is burned |
| Residual design | Models receive PyMatching's prediction as an input. They build on the state of the art instead of reinventing it |
| Hardware-relevant categories | `open` (best accuracy) and `lite` (small compute budget). Cost is exact multiply-accumulates per shot, counted from the ONNX graph, so it is deterministic and maps to FPGA/ASIC budgets |
| Stable leadership | The champion keeps the title unless beaten by 1 percentage point of error reduction |
| Fair share for the tail | Champion 70%. Other eligible models share 30% by improvement |
| Copy defence | Byte-identical files: earliest commit wins. Behavioural fingerprint: the set of shots where a model overrides PyMatching. ≥95% overlap counts as a copy |
| Safe execution | ONNX only: operator whitelist, fixed weights, no external data, size cap |

## Why Bittensor

Decoder discovery is an open-ended machine-learning search with an **objective,
cheap, exact score**, which is the ideal shape for a decentralised incentive
market. Miners bring GPUs and ideas (convolutional, recurrent and transformer
decoders, distillation for the `lite` budget). Validators need only a CPU and
Stim. Results are public and reproducible from the block hash.

## Market and go-to-market

- **Users:** quantum hardware teams (superconducting, neutral-atom, trapped-ion),
  QEC researchers, and FPGA/ASIC decoder designers.
- **Value:** drift-robust decoders lower logical error rates without new
  hardware, and the `lite` category produces models sized for real-time
  deployment.
- **Path to revenue:** (1) a public benchmark and leaderboard for credibility;
  (2) **decoder bounties**, where a hardware team pays to add its own noise
  profile as a scored task and receives the winning models; (3) licensing or
  support for production decoder deployments.

## Build plan

| Phase | Deliverable |
|---|---|
| Now (Dec 8) | Working core: Stim tasks with hidden drift, paired McNemar evaluation, ONNX guard with exact MAC counting, scoring with copy defence, champions and burn, local end-to-end simulation, tests |
| Checkpoint #2 (Dec 22) | Testnet deployment: subnet registered, 3 validators and ~10 miners, live leaderboard |
| Phase 4 (Jan 3 to 11) | Stronger reference miners (convolutional decoder), larger distance (d7), correlated-noise variant, demo video, pitch deck |

## Current status

The repository already contains a working implementation and a local simulation
of a full round. On distance 3, reference miners remove 8.2% (`open`) and 5.3%
(`lite`) of PyMatching's logical errors under drift. The PyMatching clone earns
nothing. The byte copy, the tweaked-weights copy and the cheater are all
rejected. On distance 5, simple MLPs don't beat PyMatching, so those slots burn
until a miner brings a better architecture. See `README.md` and
`scripts/simulate.py`.

## Risks and how we handle them

- **Simulation ≠ hardware.** Mitigated by drift across noise ranges now, and by
  evaluation on public experimental syndrome data and customer noise profiles on
  the roadmap.
- **Real-time decoding needs microsecond latency on-device.** The subnet
  discovers and trains decoders; the `lite` budget keeps winners small enough to
  be ported to that hardware.
- **Neural decoders scale poorly to large codes.** That is exactly the open
  research problem the market rewards; tasks grow in distance as miners improve.
