"""Chain adapter tests against the real Bittensor SDK classes, with a fake network client."""

from types import SimpleNamespace

import pytest

bt = pytest.importorskip("bittensor")

from syndrome.chain import COMMITMENT_CHANNEL, Chain  # noqa: E402


class FakeClient:
    def __init__(self):
        self.block = 1000
        self.executed = []
        hotkeys = ["hkA", "hkB", "hkC"]
        self.subnets = SimpleNamespace(metagraph=lambda netuid, commitments=False: SimpleNamespace(hotkeys=hotkeys, owner_hotkey="hkB"))
        self.store = {"hkA": SimpleNamespace(data="syn1|https://x/m.json|" + "a" * 64, block=900),
                      "hkC": SimpleNamespace(data="", block=10)}

    def block_info(self, n):
        return SimpleNamespace(hash=f"0xhash{n}")

    def read(self, name, **kw):
        if name == "commitment":  # legacy slot: empty in this fake
            return None
        assert name == "channel_commitment"
        assert kw["channel"] == COMMITMENT_CHANNEL and kw["mechid"] == 0
        return self.store.get(kw["hotkey_ss58"])

    def execute(self, intent, wallet):
        self.executed.append((intent, wallet))
        return SimpleNamespace(raise_for_failure=lambda: None)


def test_entries_reads_channel_commitments_with_commit_block():
    chain = Chain("test", 7, client=FakeClient())
    entries = chain.entries()
    assert [(e.uid, e.hotkey, e.first_seen_block) for e in entries] == [(0, "hkA", 900)]
    assert chain.block_hash(990) == "0xhash990"


def test_commit_builds_real_sdk_intent(monkeypatch):
    fake_wallet = SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5Hot"))
    monkeypatch.setattr(bt, "Wallet", lambda name, hotkey: fake_wallet)
    client = FakeClient()
    Chain("test", 7, client=client).commit("w", "h", "syn1|https://x/m.json|" + "b" * 64)
    intent, wallet = client.executed[0]
    assert isinstance(intent, bt.SetChannelCommitment)
    assert (intent.netuid, intent.channel, intent.hotkey_ss58) == (7, COMMITMENT_CHANNEL, "5Hot")
    assert intent.data.startswith("syn1|")
    assert wallet is fake_wallet


def test_commit_rejects_oversized_data(monkeypatch):
    monkeypatch.setattr(bt, "Wallet", lambda name, hotkey: SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5")))
    with pytest.raises(ValueError):
        Chain("test", 7, client=FakeClient()).commit("w", "h", "x" * 600)


def test_set_weights_passes_uid_map(monkeypatch):
    calls = {}
    monkeypatch.setattr(bt, "set_weights", lambda netuid, weights, **kw: calls.update(netuid=netuid, weights=weights, **kw))
    Chain("test", 7, client=FakeClient()).set_weights("w", "h", {0: 0.5, 3: 0.5})
    assert calls == {"netuid": 7, "weights": {0: 0.5, 3: 0.5}, "wallet": "w", "hotkey": "h", "network": "test"}


def test_burn_maps_to_owner_uid():
    from syndrome.epoch import chain_weights
    from syndrome.scoring import BURN_UID
    chain = Chain("test", 7, client=FakeClient())
    assert chain.owner_uid() == 1
    assert chain_weights({BURN_UID: 0.5, 0: 0.25, 1: 0.25}, chain.owner_uid()) == {1: 0.75, 0: 0.25}


def test_commit_falls_back_to_legacy_slot_on_old_runtimes(monkeypatch):
    monkeypatch.setattr(bt, "Wallet", lambda name, hotkey: SimpleNamespace(hotkey=SimpleNamespace(ss58_address="5Hot")))
    client = FakeClient()

    def old_runtime(intent, wallet):
        raise RuntimeError("call Commitments.set_commitment_to not found in metadata")

    submitted = []
    client.execute = old_runtime
    client.submit_call = lambda call, wallet, signer: submitted.append((call, signer)) or SimpleNamespace(
        raise_for_failure=lambda: None)
    Chain("test", 7, client=client).commit("w", "h", "syn1|http://h/m.json|" + "c" * 64)
    call, signer = submitted[0]
    assert signer == "hotkey"
    assert "set_commitment" in str(call)


def test_entries_read_legacy_slot_when_no_channel_commitment():
    client = FakeClient()
    legacy = {"hkB": SimpleNamespace(data="syn1|https://x/b.json|" + "d" * 64, block=950)}
    channel_read = client.read
    client.read = lambda name, **kw: (channel_read(name, **kw) if name == "channel_commitment"
                                      else legacy.get(kw["hotkey_ss58"]))
    entries = Chain("test", 7, client=client).entries()
    assert {(e.uid, e.first_seen_block) for e in entries} == {(0, 900), (1, 950)}
