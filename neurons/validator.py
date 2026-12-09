"""Syndrome validator.

Every EPOCH blocks:
  1. read every miner's commitment and the block it was published at,
  2. take the hash of the epoch's boundary block as the shared random seed
     (miners cannot predict it, and every validator derives the same test data),
  3. download and check models, evaluate them on fresh Stim data, and score them,
  4. set weights, and save the champion state plus a JSON report.

    python neurons/validator.py --netuid <NETUID> --network test \
        --wallet.name validator --wallet.hotkey default
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from syndrome.epoch import (  # noqa: E402
    DEFAULT_SHOTS,
    chain_weights,
    evaluate_epoch,
    load_state,
    report_to_json,
    save_state,
    summarize,
)
from syndrome.leaderboard import write_leaderboard  # noqa: E402

log = logging.getLogger("syndrome.validator")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--netuid", type=int, required=True)
    ap.add_argument("--network", default="test")
    ap.add_argument("--wallet.name", dest="wallet_name", default="default")
    ap.add_argument("--wallet.hotkey", dest="wallet_hotkey", default="default")
    ap.add_argument("--epoch-blocks", type=int, default=360, help="blocks between evaluations (~72 min)")
    ap.add_argument("--shots", type=int, default=DEFAULT_SHOTS)
    ap.add_argument("--workdir", default="runs/validator")
    ap.add_argument("--once", action="store_true", help="evaluate the latest epoch once, then exit")
    a = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    from syndrome.chain import Chain  # noqa: PLC0415

    chain = Chain(a.network, a.netuid)
    work = Path(a.workdir)
    state_path = work / "state.json"
    state = load_state(state_path)

    while True:
        block = chain.block
        boundary = block - block % a.epoch_blocks
        if state.get("last_epoch") == boundary:
            if a.once:
                return
            time.sleep(12)
            continue

        block_hash = chain.block_hash(boundary)
        log.info("epoch at block %d (hash %s)", boundary, block_hash)
        report = evaluate_epoch(
            chain.entries(), block_hash, cutoff_block=boundary, cache_dir=work / "cache",
            champions=state.get("champions"), shots=a.shots,
        )
        print(summarize(report), flush=True)
        try:
            chain.set_weights(a.wallet_name, a.wallet_hotkey, chain_weights(report.weights, chain.owner_uid()))
        except Exception as e:  # noqa: BLE001 - one failed extrinsic must not stop validation
            log.error("set_weights failed (will set again next epoch): %s", e)
        # The epoch is done whether or not the extrinsic landed: never re-run the evaluation in a loop.
        state["champions"] = report.champions
        state["last_epoch"] = boundary
        save_state(state_path, state)
        reports = work / "reports"
        reports.mkdir(parents=True, exist_ok=True)
        (reports / f"{boundary}.json").write_text(json.dumps(report_to_json(report, block_hash, boundary), indent=2))
        write_leaderboard(reports, work / "leaderboard.html")
        if a.once:
            return


if __name__ == "__main__":
    main()
