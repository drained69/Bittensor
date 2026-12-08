"""Thin adapter over the Bittensor SDK (v11+). Imported only when running on a real network.

Everything chain-specific lives here, so the rest of the package (and the tests)
runs without the SDK installed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .epoch import Entry

COMMITMENT_CHANNEL = 0
MECHID = 0


def _bt():
    try:
        import bittensor as bt  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover
        raise SystemExit("Install the chain extra first:  pip install 'bittensor>=11'") from e
    return bt


@dataclass
class Chain:
    network: str
    netuid: int

    def __post_init__(self):
        self.bt = _bt()
        self.sub = self.bt.Subtensor(self.network)

    @property
    def block(self) -> int:
        return int(self.sub.block)

    def block_hash(self, number: int) -> str:
        info = self.sub.block_info(number)
        if info is None or not info.hash:
            raise RuntimeError(f"no hash for block {number}")
        return info.hash

    def entries(self) -> list[Entry]:
        """Every registered miner's Syndrome commitment, with the block it was published at."""
        mg = self.sub.subnets.metagraph(self.netuid, commitments=False)
        out = []
        for uid, hotkey in enumerate(mg.hotkeys):
            c = self.sub.read(
                "channel_commitment", netuid=self.netuid, mechid=MECHID,
                channel=COMMITMENT_CHANNEL, hotkey_ss58=hotkey,
            )
            if c is None or not c.data:
                continue
            out.append(Entry(uid=uid, hotkey=hotkey, commitment=c.data, first_seen_block=int(c.block)))
        return out

    def commit(self, wallet_name: str, hotkey_name: str, data: str) -> None:
        bt = self.bt
        wallet = bt.Wallet(wallet_name, hotkey_name)
        intent = bt.SetChannelCommitment(
            netuid=self.netuid, mechid=MECHID, channel=COMMITMENT_CHANNEL,
            hotkey_ss58=wallet.hotkey.ss58_address, data=data,
        )
        self.sub.execute(intent, wallet).raise_for_failure()

    def set_weights(self, wallet_name: str, hotkey_name: str, weights: dict[int, float]) -> None:
        self.bt.set_weights(self.netuid, weights, wallet=wallet_name, hotkey=hotkey_name, network=self.network)
