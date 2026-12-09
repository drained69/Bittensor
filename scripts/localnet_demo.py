"""Deploy and run Syndrome end to end on a local Bittensor chain.

Uses the real tools a testnet deployment uses: disk wallets, btcli-equivalent
SDK intents, neurons/miner.py (on-chain commitments) and neurons/validator.py
(on-chain weights). Then it reads incentive back from the chain.

    docker run -d --name localnet -p 9944:9944 -p 9945:9945 \
        ghcr.io/opentensor/subtensor-localnet:devnet-ready
    python scripts/simulate.py                 # trains the miners' models (once)
    python scripts/localnet_demo.py

The dev account //Alice is pre-funded on a local chain; it funds every wallet.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
# Local run only: models are served from a local http:// server; production validators accept https only.
os.environ["SYNDROME_ALLOW_INSECURE_URLS"] = "1"

sys.path.insert(0, str(ROOT))

import bittensor as bt  # noqa: E402
from bittensor_core import Keypair  # noqa: E402

NETWORK = "local"
PORT = 8765
WALLET_PATH = Path.home() / ".bittensor" / "wallets"
MINERS = ["reference", "lite", "open", "copycat", "cheater"]


def log(msg: str) -> None:
    print(f"\n==> {msg}", flush=True)


def run(cmd: list[str]) -> str:
    print("$ " + " ".join(cmd), flush=True)
    out = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    text = (out.stdout + out.stderr).strip()
    if text:
        print("  " + "\n  ".join(text.splitlines()[-25:]), flush=True)
    if out.returncode != 0:
        raise SystemExit(f"command failed ({out.returncode})")
    return text


def execute(client, intent, wallet, what: str, retries: int = 30):
    for attempt in range(retries):
        try:
            return client.execute(intent, wallet).raise_for_failure()
        except Exception as e:  # noqa: BLE001 - localnet may need a few blocks before some calls succeed
            if attempt == retries - 1:
                raise
            print(f"  {what}: {str(e).splitlines()[0][:140]} (retrying)", flush=True)
            time.sleep(2)


def head(client) -> int:
    b = client.block  # property in SDK >= 11.3, method in 11.0
    return int(b() if callable(b) else b)


def ensure_wallet(name: str) -> bt.Wallet:
    w = bt.Wallet(name, "default")
    if not (WALLET_PATH / name / "coldkeypub.txt").exists():
        run(["btcli", "wallet", "create", "--wallet", name, "--wallet-hotkey", "default",
             "--no-password", "--n-words", "12", "--network", NETWORK])
    return w


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default="runs/simulation/miners", help="miner model folders from simulate.py")
    ap.add_argument("--extra", action="append", default=[],
                    help="MINER:TASK=PATH to add or replace a model (e.g. open:sc-d5=runs/models/sc-d5-cnn.onnx)")
    ap.add_argument("--workdir", default="runs/localnet")
    ap.add_argument("--shots", type=int, default=200_000)
    a = ap.parse_args()
    work = ROOT / a.workdir
    client = bt.Subtensor(NETWORK)
    alice_kp = Keypair.create_from_uri("//Alice")
    alice = SimpleNamespace(coldkey=alice_kp, coldkeypub=alice_kp, hotkey=alice_kp)
    log(f"connected to local chain at block {head(client)}")

    log("wallets: owner, validator and one per miner, funded by //Alice")
    names = ["owner", "validator"] + [f"miner-{m}" for m in MINERS]
    wallets = {n: ensure_wallet(n) for n in names}
    for n, w in wallets.items():
        amount = 2000 if n in ("owner", "validator") else 50
        execute(client, bt.Transfer(dest_ss58=w.coldkeypub.ss58_address, amount_tao=bt.tao(amount)), alice, f"fund {n}")
    print("  funded " + ", ".join(names))

    log("owner creates the Syndrome subnet")
    total = lambda: int(client.query(bt.storage.SubtensorModule.TotalNetworks, []))  # noqa: E731
    before = total()
    execute(client, bt.RegisterSubnet(hotkey_ss58=wallets["owner"].hotkey.ss58_address), wallets["owner"], "create subnet")
    if total() <= before:
        raise SystemExit("subnet was not created")
    netuid = total() - 1
    print(f"  netuid = {netuid}")
    execute(client, bt.StartCall(netuid=netuid), wallets["owner"], "start emissions", retries=120)
    # Plain weights, so incentive can be read back within one tempo. The chain refuses admin
    # changes during its protected weights window near each epoch boundary: retry until it closes.
    # Without this the weights stay hidden by commit-reveal and every incentive reads 0.
    execute(client, bt.SetHyperparameter(netuid=netuid, name="commit_reveal_weights_enabled", value=False),
            wallets["owner"], "disable commit-reveal", retries=300)
    print("  commit_reveal_weights_enabled = False")

    log("register the validator and miners (the owner hotkey is registered by subnet creation)")
    for n in names[1:]:
        execute(client, bt.BurnedRegister(netuid=netuid, hotkey_ss58=wallets[n].hotkey.ss58_address), wallets[n], f"register {n}")
    execute(client, bt.AddStake(hotkey_ss58=wallets["validator"].hotkey.ss58_address, netuid=netuid,
                                amount_tao=bt.tao(1000), slippage_protection=False), wallets["validator"], "stake validator")
    mg = client.subnets.metagraph(netuid, commitments=False)
    uid_of = {hk: i for i, hk in enumerate(mg.hotkeys)}
    for n in names:
        print(f"  uid {uid_of.get(wallets[n].hotkey.ss58_address)}: {n}")

    log("miners publish models: HTTP-hosted manifest + on-chain commitment via neurons/miner.py")
    hosted_root = work / "hosted"
    if hosted_root.exists():
        shutil.rmtree(hosted_root)
    hosted_root.mkdir(parents=True)
    server = subprocess.Popen([sys.executable, "-m", "http.server", str(PORT), "--bind", "127.0.0.1",
                               "--directory", str(hosted_root)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1)
    models_root = ROOT / a.models
    extra: dict[str, dict[str, Path]] = {}
    for spec in a.extra:
        who, rest = spec.split(":", 1)
        task, path = rest.split("=", 1)
        extra.setdefault(who, {})[task] = ROOT / path
    for m in MINERS:
        src = models_root / ("open" if m == "copycat" else m)
        dst = hosted_root / m
        dst.mkdir(parents=True)
        files = {p.stem: p for p in sorted(src.glob("*.onnx"))}
        files.update(extra.get("open" if m == "copycat" else m, {}))
        cmd = [sys.executable, "neurons/miner.py"]
        for task, p in files.items():
            hosted = Path(shutil.copy(p, dst / f"{task}.onnx"))
            cmd += ["--model", f"{task}=http://127.0.0.1:{PORT}/{m}/{task}.onnx:{hosted}"]
        manifest = dst / "m.json"
        cmd += ["--manifest-out", str(manifest), "--manifest-url", f"http://127.0.0.1:{PORT}/{m}/m.json",
                "--netuid", str(netuid), "--network", NETWORK, "--wallet.name", f"miner-{m}",
                "--wallet.hotkey", "default"] + (["--no-check"] if m == "cheater" else [])
        run(cmd)
        time.sleep(1)  # distinct commit blocks: the copycat commits after the original

    log("validator: one epoch with neurons/validator.py (reads commitments, evaluates, sets weights)")
    vwork = work / "validator"
    if vwork.exists():
        shutil.rmtree(vwork)
    try:
        run([sys.executable, "neurons/validator.py", "--netuid", str(netuid), "--network", NETWORK,
             "--wallet.name", "validator", "--wallet.hotkey", "default", "--epoch-blocks", "20",
             "--shots", str(a.shots), "--workdir", str(vwork), "--once"])
    finally:
        server.terminate()

    log("wait for the subnet's next epoch (tempo), then read incentive back from the chain")
    start = head(client)
    while True:
        time.sleep(5)
        mg = client.subnets.metagraph(netuid, commitments=False)
        if any(float(n.incentive or 0) > 0 for n in mg.neurons) or head(client) > start + 2 * 360 + 20:
            break
    print(f"  block {head(client)}")
    rows = []
    for n in names:
        uid = uid_of.get(wallets[n].hotkey.ss58_address)
        neuron = mg.neurons[uid]
        rows.append({"uid": uid, "wallet": n, "incentive": float(getattr(neuron, "incentive", 0.0) or 0.0),
                     "dividends": float(getattr(neuron, "dividends", 0.0) or 0.0)})
    print(f"\n{'uid':>4}  {'wallet':<18} {'incentive':>10} {'dividends':>10}")
    for r in rows:
        print(f"{r['uid']:>4}  {r['wallet']:<18} {r['incentive']:>10.4f} {r['dividends']:>10.4f}")
    (work / "chain_result.json").write_text(json.dumps({"netuid": netuid, "block": head(client), "neurons": rows}, indent=2))
    print(f"\nleaderboard: {vwork / 'leaderboard.html'}\nresult: {work / 'chain_result.json'}")
    if not any(r["incentive"] > 0 for r in rows):
        raise SystemExit("no incentive was paid: the weights did not reach the chain's epoch")


if __name__ == "__main__":
    main()
