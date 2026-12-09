import hashlib
import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import helper

from syndrome.data import derive_seed, generate
from syndrome.epoch import Entry, evaluate_epoch
from syndrome.evaluate import compare, predict
from syndrome.guard import ModelRejected, inspect_model
from syndrome.models import export_mlp, export_reference, train_mlp
from syndrome.protocol import BadCommitment, Commitment, resolve, write_manifest
from syndrome.scoring import BURN_UID, Submission, override_similarity, run_round
from syndrome.tasks import TASKS

D3 = TASKS["sc-d3"]


@pytest.fixture(scope="module")
def trained(tmp_path_factory):
    root = tmp_path_factory.mktemp("models")
    params = train_mlp("sc-d3", hidden=(64, 64), shots=800_000, epochs=6, seed=3, log=lambda *_: None)
    return root, params, export_mlp("sc-d3", params, root / "mlp.onnx")


@pytest.fixture(scope="module")
def batch():
    return generate("sc-d3", derive_seed("0xfeed", "sc-d3"), 300_000)


def test_seed_is_deterministic_and_task_specific():
    assert derive_seed("0xabc", "sc-d3") == derive_seed("0xabc", "sc-d3")
    assert derive_seed("0xabc", "sc-d3") != derive_seed("0xabc", "sc-d5")
    assert derive_seed("0xabc", "sc-d3") != derive_seed("0xabd", "sc-d3")


def test_validators_generate_identical_data():
    a = generate("sc-d3", 42, 5_000)
    b = generate("sc-d3", 42, 5_000)
    assert np.array_equal(a.detectors, b.detectors)
    assert np.array_equal(a.observable, b.observable)
    assert a.model_input().shape == (5_000, D3.input_width)


def test_reference_model_equals_pymatching(tmp_path, batch):
    path = export_reference("sc-d3", tmp_path / "ref.onnx")
    r = compare(predict(path, batch), batch)
    assert r.wins == r.losses == 0
    assert not r.significant


def test_trained_model_beats_pymatching_significantly(trained, batch):
    _, _, path = trained
    r = compare(predict(path, batch), batch)
    assert r.improvement > 0
    assert r.significant


def test_guard_counts_macs_exactly(trained):
    _, params, path = trained
    info = inspect_model(path, D3)
    weight_macs = D3.input_width * 1 + sum(params[i].size for i in range(0, len(params), 2))
    assert info.macs_per_shot >= weight_macs
    assert info.macs_per_shot < weight_macs + 1_000  # elementwise work is small


def test_guard_rejects_forbidden_operator(tmp_path, trained):
    _, _, path = trained
    m = onnx.load(str(path))
    m.graph.node.append(helper.make_node("Cast", ["logit"], ["unused"], to=onnx.TensorProto.FLOAT))
    bad = tmp_path / "bad.onnx"
    onnx.save(m, str(bad))
    with pytest.raises(ModelRejected, match="Cast"):
        inspect_model(bad, D3)


def test_guard_rejects_wrong_input_width(tmp_path):
    path = export_reference("sc-d5", tmp_path / "d5.onnx")
    with pytest.raises(ModelRejected, match="input"):
        inspect_model(path, D3)


def test_commitment_roundtrip_and_validation():
    c = Commitment("https://example.org/m.json", "a" * 64)
    assert Commitment.decode(c.encode()) == c
    for bad in ["", "syn1|ftp://x|" + "a" * 64, "syn1|https://x|nothex", "other|https://x|" + "a" * 64]:
        with pytest.raises(BadCommitment):
            Commitment.decode(bad)


def test_production_accepts_https_only(monkeypatch):
    monkeypatch.delenv("SYNDROME_ALLOW_INSECURE_URLS", raising=False)
    for scheme in ("file:///etc/passwd", "http://10.0.0.1/m.json"):
        with pytest.raises(BadCommitment, match="scheme"):
            Commitment.decode(f"syn1|{scheme}|" + "a" * 64)
    monkeypatch.setenv("SYNDROME_ALLOW_INSECURE_URLS", "1")
    Commitment.decode("syn1|file:///tmp/m.json|" + "a" * 64)


def test_cache_cannot_be_poisoned_with_another_miners_hash(tmp_path, trained, monkeypatch):
    """An attacker claims the victim's model hash but serves garbage. The garbage must
    not land in the cache under that hash, or the victim's model would be rejected."""
    monkeypatch.setenv("SYNDROME_ALLOW_INSECURE_URLS", "1")
    _, _, good = trained
    junk = tmp_path / "junk.onnx"
    junk.write_bytes(b"not a model")
    victim_sha = hashlib.sha256(Path(good).read_bytes()).hexdigest()
    cache = tmp_path / "cache"

    def commit(name, url):
        body = json.dumps({"version": 1, "models": {"sc-d3": {"url": url, "sha256": victim_sha}}})
        m = tmp_path / f"{name}.json"
        m.write_text(body)
        return Commitment(m.resolve().as_uri(), hashlib.sha256(body.encode()).hexdigest()).encode()

    attacker = resolve(1, "attacker", commit("a", junk.resolve().as_uri()), 10, cache)
    assert attacker == []  # skipped: its file does not match the hash it claimed
    assert not (cache / "models" / f"{victim_sha}.onnx").exists()
    victim = resolve(2, "victim", commit("v", Path(good).resolve().as_uri()), 20, cache)
    assert len(victim) == 1 and inspect_model(victim[0].model_path, D3).sha256 == victim_sha


def test_guard_counts_matmul_applied_to_every_row(tmp_path):
    """Reshaping the input to [batch, k, n] must not let k MatMuls count as one."""
    k, n = 5, D3.input_width // 5
    assert k * n == D3.input_width
    w = helper.make_tensor("w", onnx.TensorProto.FLOAT, [n, 1000], np.zeros(n * 1000, dtype=np.float32))
    shape = helper.make_tensor("s", onnx.TensorProto.INT64, [3], [-1, k, n])
    shape2 = helper.make_tensor("s2", onnx.TensorProto.INT64, [2], [-1, k * 1000])
    w2 = helper.make_tensor("w2", onnx.TensorProto.FLOAT, [k * 1000, 1], np.zeros(k * 1000, dtype=np.float32))
    g = helper.make_graph(
        [helper.make_node("Reshape", ["x", "s"], ["r"]), helper.make_node("MatMul", ["r", "w"], ["h"]),
         helper.make_node("Reshape", ["h", "s2"], ["f"]), helper.make_node("MatMul", ["f", "w2"], ["y"])],
        "g", [helper.make_tensor_value_info("x", onnx.TensorProto.FLOAT, ["b", D3.input_width])],
        [helper.make_tensor_value_info("y", onnx.TensorProto.FLOAT, ["b", 1])], [w, shape, shape2, w2])
    path = tmp_path / "hidden.onnx"
    onnx.save(helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)]), str(path))
    info = inspect_model(path, D3)
    assert info.macs_per_shot >= k * n * 1000 + k * 1000


def test_override_similarity():
    a = np.zeros(1000, bool)
    a[:100] = True
    assert override_similarity(a, a) == 1.0
    assert override_similarity(a, np.zeros(1000, bool)) == 0.0  # a PyMatching clone matches nobody
    b = a.copy()
    b[:50] = False
    b[100:150] = True
    assert override_similarity(a, b) == pytest.approx(50 / 150)


def _sub(uid, path, block, task="sc-d3"):
    from syndrome.guard import sha256_file
    return Submission(uid=uid, hotkey=f"hk{uid}", task_id=task, sha256=sha256_file(path),
                      first_seen_block=block, model_path=Path(path))


def test_round_pays_real_progress_and_rejects_copies(tmp_path, trained, batch):
    root, params, good = trained
    ref = export_reference("sc-d3", tmp_path / "ref.onnx")
    copy = tmp_path / "copy.onnx"
    copy.write_bytes(Path(good).read_bytes())
    rng = np.random.default_rng(1)
    tweaked = export_mlp("sc-d3", [p + rng.normal(0, 1e-4, p.shape).astype(np.float32) for p in params],
                         tmp_path / "tweak.onnx")
    subs = [_sub(1, ref, 10), _sub(2, good, 20), _sub(3, copy, 30), _sub(4, tweaked, 40)]
    report = run_round(subs, {"sc-d3": batch})

    by_uid = {o.submission.uid: o for o in report.outcomes["sc-d3"]}
    assert by_uid[1].categories == []  # no real progress
    assert "duplicate" in by_uid[3].rejected
    assert "overrides PyMatching" in by_uid[4].rejected
    assert report.champions["sc-d3/open"]["uid"] == 2
    assert report.champions["sc-d3/lite"]["uid"] == 2
    assert set(report.weights) == {2}
    assert sum(report.weights.values()) == pytest.approx(1.0)


def test_nobody_improving_means_burn(tmp_path, batch):
    ref = export_reference("sc-d3", tmp_path / "ref.onnx")
    report = run_round([_sub(1, ref, 10)], {"sc-d3": batch})
    assert report.weights == {BURN_UID: pytest.approx(1.0)}
    assert report.champions == {}


def test_incumbent_keeps_title_unless_beaten_by_margin(tmp_path, trained, batch, monkeypatch):
    import syndrome.scoring as scoring
    _, _, good = trained
    other_params = train_mlp("sc-d3", hidden=(64, 64), shots=800_000, epochs=6, seed=11, log=lambda *_: None)
    other = export_mlp("sc-d3", other_params, tmp_path / "other.onnx")
    subs = [_sub(2, good, 20), _sub(5, other, 50)]
    first = run_round(subs, {"sc-d3": batch})
    eligible = {o.submission.uid for o in first.outcomes["sc-d3"] if "open" in o.categories}
    assert eligible == {2, 5}, "both independently trained models should beat PyMatching"
    best = first.champions["sc-d3/open"]["uid"]
    worse = ({2, 5} - {best}).pop()
    incumbent = {"sc-d3/open": {"hotkey": f"hk{worse}", "sha256": next(s.sha256 for s in subs if s.uid == worse)}}

    monkeypatch.setattr(scoring, "CHAMPION_MARGIN", 1.0)  # nobody can beat the incumbent by 100 points
    assert run_round(subs, {"sc-d3": batch}, champions=incumbent).champions["sc-d3/open"]["uid"] == worse
    monkeypatch.setattr(scoring, "CHAMPION_MARGIN", 0.0)  # any improvement takes the title
    assert run_round(subs, {"sc-d3": batch}, champions=incumbent).champions["sc-d3/open"]["uid"] == best


def test_epoch_end_to_end_with_manifests(tmp_path, trained, monkeypatch):
    monkeypatch.setenv("SYNDROME_ALLOW_INSECURE_URLS", "1")
    _, _, good = trained
    manifest, sha = write_manifest({"sc-d3": (Path(good).resolve().as_uri(), good)}, tmp_path / "m.json")
    commitment = Commitment(manifest.resolve().as_uri(), sha).encode()
    late = Entry(uid=9, hotkey="late", commitment=commitment, first_seen_block=500)
    ok = Entry(uid=2, hotkey="hk2", commitment=commitment, first_seen_block=100)
    junk = Entry(uid=7, hotkey="junk", commitment="hello", first_seen_block=50)
    block_hash = "0x" + hashlib.sha256(b"b").hexdigest()
    report = evaluate_epoch([ok, late, junk], block_hash, cutoff_block=360, cache_dir=tmp_path / "cache",
                            shots=100_000, tasks=["sc-d3"])
    uids = {o.submission.uid for o in report.outcomes["sc-d3"]}
    assert uids == {2}  # junk commitment skipped, late commitment waits for next epoch
    assert report.weights.get(2, 0) > 0.9


def test_leaderboard_renders_champions_and_burn(tmp_path, trained, monkeypatch):
    monkeypatch.setenv("SYNDROME_ALLOW_INSECURE_URLS", "1")
    import json

    from syndrome.epoch import report_to_json
    from syndrome.leaderboard import write_leaderboard
    _, _, good = trained
    manifest, sha = write_manifest({"sc-d3": (Path(good).resolve().as_uri(), good)}, tmp_path / "m.json")
    entry = Entry(uid=2, hotkey="hk2abcdefghijk", commitment=Commitment(manifest.resolve().as_uri(), sha).encode(),
                  first_seen_block=1)
    reports = tmp_path / "reports"
    reports.mkdir()
    for block in (360, 720):
        bh = f"0x{block:064x}"
        rep = evaluate_epoch([entry], bh, cutoff_block=block, cache_dir=tmp_path / "c", shots=100_000, tasks=["sc-d3"])
        (reports / f"{block}.json").write_text(json.dumps(report_to_json(rep, bh, block)))
    page = write_leaderboard(reports, tmp_path / "lb.html").read_text()
    assert "Syndrome leaderboard" in page and "Epoch 2 at block 720" in page
    assert "uid 2" in page
    assert "No model beats the reference yet" in page  # sc-d5 had no submissions
