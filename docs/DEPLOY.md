# Deploying Syndrome on the Bittensor testnet

Commands are for `btcli` and the `bittensor` SDK **v11**. Every chain command
takes `--network test`. You need testnet TAO for the subnet creation cost and
registrations (ask in the Bittensor community Discord or the hackathon
Telegram). Ask early: creating a subnet burns a lot of testnet TAO.

Validators download models over **https only**, so miners host their files on
an https URL such as a Hugging Face repo (step 3).

## 0. Install

```bash
git clone <this repo> syndrome && cd syndrome
pip install -r requirements.txt "bittensor>=11" pytest   # bittensor includes btcli
python -m pytest -q                  # 24 tests
```

## Rehearse locally first (no TAO needed)

```bash
docker run -d --name localnet -p 9944:9944 -p 9945:9945 \
  ghcr.io/opentensor/subtensor-localnet:devnet-ready
python scripts/simulate.py          # trains the demo miners' models
python scripts/localnet_demo.py     # owner, validator, 5 miners, one full epoch
```

The newest published localnet image (July 2026) predates SDK 11.3, so run the
demo with the matching SDK in a separate virtualenv:
`python -m venv --system-site-packages .venv-local && .venv-local/bin/pip install bittensor==11.0.0`,
then `.venv-local/bin/python scripts/localnet_demo.py`. The Syndrome chain
adapter works with both SDK versions and both commitment systems.

## 1. Wallets

```bash
btcli wallet create --wallet owner     --wallet-hotkey default
btcli wallet create --wallet validator --wallet-hotkey default
btcli wallet create --wallet miner1    --wallet-hotkey default
btcli wallet balance --wallet owner --network test
```

## 2. Create the subnet (owner)

```bash
btcli subnets create-cost --network test
btcli subnets create --wallet owner --network test      # note the netuid it prints
```

Creating the subnet registers the owner hotkey on it automatically (uid 0);
Syndrome burns the emission of slots with no progress by setting that weight on
the owner's uid. Then start emissions and switch to plain weights, so incentive
shows up one epoch after the validator sets weights:

```bash
btcli hparams check-start --netuid <NETUID> --network test   # when start is allowed
btcli hparams start --netuid <NETUID> --wallet owner --network test
btcli hparams set --netuid <NETUID> --name commit_reveal_weights_enabled --value false \
  --wallet owner --network test
```

If `hparams set` answers that admin operations are prohibited during the
protected weights window, wait a few minutes and run it again.

## 3. Validator

```bash
btcli subnets register --netuid <NETUID> --wallet validator --network test
btcli stake add --netuid <NETUID> --hotkey <VALIDATOR_HOTKEY_SS58> --amount-tao 100 \
  --wallet validator --network test          # stake for a validator permit
python neurons/validator.py --netuid <NETUID> --network test \
  --wallet.name validator --wallet.hotkey default
```

Or with Docker:

```bash
docker build -t syndrome .
docker run -d --name syndrome-validator \
  -v ~/.bittensor:/root/.bittensor -v $PWD/runs:/app/runs syndrome \
  python neurons/validator.py --netuid <NETUID> --network test \
  --wallet.name validator --wallet.hotkey default
```

Every epoch (360 blocks, about 72 minutes) the validator writes:

| File | What |
|---|---|
| `runs/validator/reports/<block>.json` | full scoring report for that epoch |
| `runs/validator/leaderboard.html` | public leaderboard; host it anywhere static |
| `runs/validator/state.json` | champions and last evaluated epoch (safe to restart) |

A validator needs only a CPU: evaluating 200k shots per task takes seconds.

## 4. Miners

```bash
btcli subnets register --netuid <NETUID> --wallet miner1 --network test

# Train (or bring your own ONNX model with the same input/output contract)
python scripts/train.py --task sc-d3 --hidden 64 64   --out runs/miner1/sc-d3.onnx
python scripts/train.py --task sc-d5 --hidden 256 256 --out runs/miner1/sc-d5.onnx

# Write the manifest (prints the commitment string; nothing goes on chain yet)
python neurons/miner.py \
  --model sc-d3=https://huggingface.co/<you>/syndrome/resolve/main/sc-d3.onnx:runs/miner1/sc-d3.onnx \
  --model sc-d5=https://huggingface.co/<you>/syndrome/resolve/main/sc-d5.onnx:runs/miner1/sc-d5.onnx \
  --manifest-out runs/miner1/manifest.json \
  --manifest-url https://huggingface.co/<you>/syndrome/resolve/main/manifest.json

# Upload the models and manifest to the URLs above (a public Hugging Face model repo):
pip install -U huggingface_hub && hf auth login
hf upload <you>/syndrome runs/miner1 .      # older huggingface_hub: huggingface-cli upload

# Then commit on chain (same command plus chain flags)
python neurons/miner.py ...same --model/--manifest flags... \
  --netuid <NETUID> --network test --wallet.name miner1 --wallet.hotkey default
```

The commitment is about 110 bytes (`syn1|<url>|<sha256>`); the chain allows 512.
Upload *before* committing: a validator that fetches a missing file skips you for
that epoch.

## 5. Checkpoint #2 demo checklist

- [ ] Subnet created on testnet; netuid recorded in the README
- [ ] 3 validators running (owner can run one, plus two teammates or friends)
- [ ] ~10 miners: reference clone, lite and open MLPs at a few seeds, plus
      deliberately bad actors (copycat, tweaked copy, forbidden operator) to show
      the defences live
- [ ] `leaderboard.html` published and linked from the submission
- [ ] Screenshot of `btcli subnets metagraph --netuid <NETUID> --network test`
      showing incentive flowing to champions

## Troubleshooting

- **Validator logs `set_weights failed`**: the hotkey lacks a validator permit
  (stake more) or hit the weights rate limit. The epoch is still recorded, and
  weights are set again next epoch.
- **Miner never appears in reports**: check the commitment with
  `btcli commitments --help`. The manifest and model hashes must match the files
  exactly; re-run `neurons/miner.py` after any change.
- **Model rejected**: run `python neurons/miner.py` without `--netuid`. It
  applies the validator's exact checks locally.
