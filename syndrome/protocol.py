"""How miners publish models, and how validators turn commitments into submissions.

Miners run no server. A miner:
  1. uploads one ONNX model per task, plus a small JSON manifest, to any public URL
     (for example a Hugging Face repo),
  2. writes one short commitment string to the chain:
         syn1|<manifest_url>|<manifest_sha256>

Manifest format:
    {"version": 1, "models": {"sc-d3": {"url": "...", "sha256": "..."}, ...}}

Validators record the block where they first saw each commitment. That block is
the submission time used for the copy defence and for the round cutoff.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .guard import MAX_MODEL_BYTES, sha256_file
from .scoring import Submission
from .tasks import TASKS

log = logging.getLogger("syndrome")

PREFIX = "syn1"
MAX_MANIFEST_BYTES = 64 * 1024


class BadCommitment(ValueError):
    pass


def allowed_schemes() -> tuple[str, ...]:
    """Only https in production: http:// and file:// would let a miner make validators
    read local files or probe their private network. Local runs opt in explicitly."""
    if os.environ.get("SYNDROME_ALLOW_INSECURE_URLS") == "1":
        return ("https://", "http://", "file://")
    return ("https://",)


@dataclass(frozen=True)
class Commitment:
    manifest_url: str
    manifest_sha256: str

    def encode(self) -> str:
        return f"{PREFIX}|{self.manifest_url}|{self.manifest_sha256}"

    @classmethod
    def decode(cls, raw: str) -> Commitment:
        parts = (raw or "").strip().split("|")
        if len(parts) != 3 or parts[0] != PREFIX:
            raise BadCommitment(f"not a {PREFIX} commitment")
        url, sha = parts[1], parts[2].lower()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            raise BadCommitment("bad manifest hash")
        if not url.startswith(allowed_schemes()):
            raise BadCommitment("unsupported URL scheme")
        return cls(url, sha)


def fetch(url: str, dest: Path, max_bytes: int, sha256: str) -> Path:
    """Download url and store it at dest only if its hash matches.

    Files are cached under their hash, so an unverified write would let one miner
    plant garbage under another miner's hash and get that miner's model rejected.
    """
    with urllib.request.urlopen(url, timeout=60) as r:  # noqa: S310 - scheme checked in decode
        if not r.geturl().startswith(allowed_schemes()):
            raise BadCommitment("redirected to an unsupported URL scheme")
        data = r.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise BadCommitment(f"{url} exceeds {max_bytes} bytes")
    if hashlib.sha256(data).hexdigest() != sha256:
        raise BadCommitment(f"{url} does not match its committed hash")
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    tmp.write_bytes(data)
    tmp.replace(dest)
    return dest


def resolve(uid: int, hotkey: str, raw_commitment: str, first_seen_block: int, cache_dir: Path) -> list[Submission]:
    """Download a miner's manifest and models; return one Submission per task."""
    c = Commitment.decode(raw_commitment)
    cache_dir = Path(cache_dir)
    manifest_path = cache_dir / "manifests" / f"{c.manifest_sha256}.json"
    if not manifest_path.exists() or sha256_file(manifest_path) != c.manifest_sha256:
        fetch(c.manifest_url, manifest_path, MAX_MANIFEST_BYTES, c.manifest_sha256)
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("version") != 1 or not isinstance(manifest.get("models"), dict):
        raise BadCommitment("unsupported manifest")

    subs = []
    for task_id, entry in manifest["models"].items():
        if task_id not in TASKS:
            continue
        try:  # one bad model must not drop the miner's other tasks
            ref = Commitment.decode(f"{PREFIX}|{entry['url']}|{entry['sha256']}")  # checks scheme and hash
            sha = ref.manifest_sha256
            model_path = cache_dir / "models" / f"{sha}.onnx"
            if not model_path.exists():
                fetch(ref.manifest_url, model_path, MAX_MODEL_BYTES, sha)
        except (BadCommitment, OSError, KeyError, TypeError) as err:
            log.info("uid %s %s: skipped model (%s)", uid, task_id, err)
            continue
        subs.append(Submission(uid=uid, hotkey=hotkey, task_id=task_id, sha256=sha,
                               first_seen_block=first_seen_block, model_path=model_path))
    return subs


def write_manifest(models: dict[str, tuple[str, str | Path]], path: str | Path) -> tuple[Path, str]:
    """models: task_id -> (public_url, local_path_of_same_file). Returns (manifest_path, sha256)."""
    body = {"version": 1, "models": {t: {"url": url, "sha256": sha256_file(p)} for t, (url, p) in models.items()}}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(body, indent=2, sort_keys=True))
    return path, hashlib.sha256(path.read_bytes()).hexdigest()
