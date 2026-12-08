"""Thin adapter over the Bittensor SDK (v11+). Imported only when running on a real network.

Everything chain-specific lives here, so the rest of the package (and the tests)
runs without the SDK installed.
"""

from __future__ import annotations

from dataclasses import dataclass

from .epoch import Entry

COMMITMENT_CHANNEL = 0
MECHID = 0
MAX_COMMITMENT_BYTES = 512  # raw commitment fields carry at most 512 bytes (SDK v11)
LEGACY_MAX_BYTES = 128  # legacy Raw fields on older runtimes


def _missing_channel_support(error: Exception) -> bool:
    text = str(error).lower()
    return "set_commitment_to" in text or "channel" in text and "not found" in text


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

    client: object | None = None  # injectable for tests; defaults to bt.Subtensor(network)

    def __post_init__(self):
        self.bt = _bt()
        self.sub = self.client if self.client is not None else self.bt.Subtensor(self.network)

    @property
    def block(self) -> int:
        b = self.sub.block  # a property in SDK >= 11.3, a method in 11.0
        return int(b() if callable(b) else b)

    def block_hash(self, number: int) -> str:
        info = self.sub.block_info(number)
        if info is None or not info.hash:
            raise RuntimeError(f"no hash for block {number}")
        return info.hash

    def owner_uid(self) -> int:
        """uid of the subnet owner's hotkey: weight sent there is burned. Falls back to 0."""
        mg = self.sub.subnets.metagraph(self.netuid, commitments=False)
        owner = getattr(mg, "owner_hotkey", None)
        return mg.hotkeys.index(owner) if owner in mg.hotkeys else 0

    def entries(self) -> list[Entry]:
        """Every registered miner's Syndrome commitment, with the block it was published at."""
        mg = self.sub.subnets.metagraph(self.netuid, commitments=False)
        out = []
        for uid, hotkey in enumerate(mg.hotkeys):
            try:
                c = self.sub.read(
                    "channel_commitment", netuid=self.netuid, mechid=MECHID,
                    channel=COMMITMENT_CHANNEL, hotkey_ss58=hotkey,
                )
            except ValueError:  # SDK without channel commitments ("Unknown read")
                c = None
            if c is None or not c.data:  # chains without channel commitments: legacy slot
                c = self.sub.read("commitment", netuid=self.netuid, hotkey_ss58=hotkey)
            if c is None or not c.data:
                continue
            out.append(Entry(uid=uid, hotkey=hotkey, commitment=c.data, first_seen_block=int(c.block)))
        return out

    def commit(self, wallet_name: str, hotkey_name: str, data: str) -> None:
        bt = self.bt
        wallet = bt.Wallet(wallet_name, hotkey_name)
        if len(data.encode()) > MAX_COMMITMENT_BYTES:
            raise ValueError(f"commitment is longer than {MAX_COMMITMENT_BYTES} bytes")
        if hasattr(bt, "SetChannelCommitment"):
            intent = bt.SetChannelCommitment(
                netuid=self.netuid, mechid=MECHID, channel=COMMITMENT_CHANNEL,
                hotkey_ss58=wallet.hotkey.ss58_address, data=data,
            )
            try:
                self.sub.execute(intent, wallet).raise_for_failure()
                return
            except Exception as e:  # noqa: BLE001
                if not _missing_channel_support(e):
                    raise
        self._commit_legacy(wallet, data)

    def _commit_legacy(self, wallet, data: str) -> None:
        """Older runtimes (before channel commitments) only have the legacy, hotkey-signed slot."""
        payload = data.encode()
        if len(payload) > LEGACY_MAX_BYTES:
            raise ValueError(f"legacy commitments hold at most {LEGACY_MAX_BYTES} bytes")
        info = {"fields": [{f"Raw{len(payload)}": payload}]}
        call = self.bt.calls.Commitments.set_commitment(self.netuid, info)
        self.sub.submit_call(call, wallet, signer="hotkey").raise_for_failure()

    def set_weights(self, wallet_name: str, hotkey_name: str, weights: dict[int, float]) -> None:
        self.bt.set_weights(self.netuid, weights, wallet=wallet_name, hotkey=hotkey_name, network=self.network)
