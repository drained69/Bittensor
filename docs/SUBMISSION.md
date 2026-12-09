# Submission checklist: 2026 Bittensor Global Hackathon, Track 1

| Requirement | Where | Status |
|---|---|---|
| Project overview and track | `docs/PROPOSAL.md` (Track 1: Build a Subnet) | ready |
| Open-source repo with setup instructions | `README.md`, `docs/DEPLOY.md`, MIT `LICENSE` | ready (make the repo public before submitting) |
| Disclosure of pre-existing work | `README.md`, "Originality and licence" (all code new) | ready |
| Working prototype | `scripts/simulate.py`, `scripts/localnet_demo.py` (runs on a Bittensor chain) | ready |
| Demo video | `docs/demo/syndrome-demo.mp4` (80 s, real run output; regenerate with `scripts/make_demo_video.py`) | ready; upload to YouTube or similar and paste the link |
| Testnet deployment and NetUID (Track 1) | `docs/DEPLOY.md` steps 1–4 | **to do**: needs your wallet and testnet TAO; record the NetUID here |
| Pitch deck / go-to-market | Syndrome pitch deck (Claude artifact; export to PDF or PPTX from its Share menu) | ready; fill in the `[repository link]` and `[team name]` placeholders |

## Deadlines (UTC+8, from the hackathon page)

| Milestone | Window | What to submit |
|---|---|---|
| Checkpoint #1: Project Proposal | Nov 30 16:00 to **Dec 9 15:59** | `docs/PROPOSAL.md` |
| Checkpoint #2: Working Prototype | Dec 13 16:00 to **Dec 22 15:59** | repo, demo video, testnet NetUID |
| Final Submission | Jan 10 16:00 to **Jan 12, 2027 15:59** | everything above plus the pitch deck |

Teams are 1 to 5 people; each person joins one team. Prize payouts need KYC and a
wallet that can receive USDC.

## Key numbers (all reproducible from this repo)

| Claim | Number | Source |
|---|---|---|
| Drift costs matching | under 1% | `scripts/headroom.py` |
| Correlations worth at distance 5 | 14% (2.75% → 2.35%) | `scripts/headroom.py` |
| Open champion vs correlated PyMatching, d3 | −7.1% / −7.7% (p < 10⁻⁴⁰) | `scripts/simulate.py` |
| Lite champion, d3 | −5.2% / −5.1% (p < 10⁻²²) | `scripts/simulate.py` |
| On-chain incentive | owner/burn 0.500, lite 0.325, open 0.175, others 0 | `scripts/localnet_demo.py` |
| 3D CNN at distance 5 (4M shots, ~25 min CPU) | −0.35%, not significant (parity) | `scripts/train_cnn.py` |
| Tests | 24 passing | `python -m pytest -q` |
