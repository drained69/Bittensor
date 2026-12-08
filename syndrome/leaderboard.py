"""Render validator reports into a single self-contained HTML leaderboard (no external assets)."""

from __future__ import annotations

import html
import json
from pathlib import Path

from .scoring import BURN_UID
from .tasks import CATEGORIES, TASKS, mac_budget

CSS = """
:root{--bg:#fbfbfa;--fg:#1d1d1f;--mut:#6b6b70;--line:#e4e4e2;--card:#fff;--acc:#2f6fdb;--good:#1f8a4c;--bad:#b3261e}
@media (prefers-color-scheme:dark){:root{--bg:#141416;--fg:#ececee;--mut:#9a9aa1;--line:#2a2a2e;--card:#1c1c1f;--acc:#7aa7ff;--good:#5ec48a;--bad:#ff8a80}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1040px;margin:0 auto;padding:32px 20px 64px}h1{font-size:26px;margin:0 0 4px}h2{font-size:18px;margin:36px 0 12px}
.sub{color:var(--mut);margin:0 0 24px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px 16px}.k{color:var(--mut);font-size:13px}
.v{font-size:26px;font-weight:600;font-variant-numeric:tabular-nums}.v.none{font-size:16px;color:var(--mut);font-weight:500}
table{width:100%;border-collapse:collapse;background:var(--card);border:1px solid var(--line);border-radius:10px;overflow:hidden;font-variant-numeric:tabular-nums}
th,td{padding:8px 10px;border-bottom:1px solid var(--line);text-align:right;font-size:14px}th{color:var(--mut);font-weight:500;background:var(--bg)}
td.l,th.l{text-align:left}tr:last-child td{border-bottom:0}.good{color:var(--good)}.bad{color:var(--bad)}.mut{color:var(--mut)}
code{font-size:13px}.tag{display:inline-block;padding:1px 7px;border-radius:99px;border:1px solid var(--line);font-size:12px;margin-left:4px}
svg text{fill:var(--mut);font-size:11px}footer{margin-top:40px;color:var(--mut);font-size:13px}
"""


def _pct(x: float | None) -> str:
    return "–" if x is None else f"{100 * x:+.2f}%"


def _history_svg(history: list[tuple[str, dict]], slot: str) -> str:
    pts = [(i, c[slot]["improvement"]) for i, (_, c) in enumerate(history) if slot in c]
    if len(history) < 2 or not pts:
        return ""
    w, h, pad = 300, 90, 24
    top = max(0.01, max(v for _, v in pts) * 1.15)
    xs = lambda i: pad + (w - 2 * pad) * i / (len(history) - 1)  # noqa: E731
    ys = lambda v: h - pad / 2 - (h - pad) * v / top  # noqa: E731
    path = " ".join(f"{'M' if j == 0 else 'L'}{xs(i):.1f},{ys(v):.1f}" for j, (i, v) in enumerate(pts))
    dots = "".join(f'<circle cx="{xs(i):.1f}" cy="{ys(v):.1f}" r="2.5" fill="var(--acc)"/>' for i, v in pts)
    return (f'<svg viewBox="0 0 {w} {h}" width="100%" role="img" aria-label="champion improvement by epoch">'
            f'<line x1="{pad}" x2="{w - pad}" y1="{ys(0):.1f}" y2="{ys(0):.1f}" stroke="var(--line)"/>'
            f'<path d="{path}" fill="none" stroke="var(--acc)" stroke-width="2"/>{dots}'
            f'<text x="{pad}" y="{h - 2}">epoch 1</text><text x="{w - pad}" y="{h - 2}" text-anchor="end">'
            f'epoch {len(history)}</text></svg>')


def render(reports: list[dict]) -> str:
    if not reports:
        return "<!DOCTYPE html><title>Syndrome leaderboard</title><p>No epochs evaluated yet.</p>"
    latest = reports[-1]
    history = [(r.get("block_hash", ""), r.get("champions", {})) for r in reports]
    e = html.escape
    out = [f"<!DOCTYPE html><html lang=en><head><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'>"
           f"<title>Syndrome leaderboard</title><style>{CSS}</style></head><body><main>",
           "<h1>Syndrome leaderboard</h1>",
           f"<p class=sub>Quantum error-correction decoders, scored against correlated PyMatching on fresh Stim "
           f"simulations under hidden noise drift. Epoch {len(reports)}"
           f"{' at block ' + str(latest['block']) if latest.get('block') is not None else ''} · seed "
           f"<code>{e(str(latest.get('block_hash', ''))[:18])}…</code></p>",
           "<h2>Champions</h2><div class=grid>"]
    for task_id in TASKS:
        for cat in CATEGORIES:
            slot = f"{task_id}/{cat}"
            c = latest.get("champions", {}).get(slot)
            budget = mac_budget(TASKS[task_id], cat)
            body = (f"<div class='v good'>{_pct(c['improvement'])}</div><div class=k>fewer logical errors · uid {c['uid']} "
                    f"<code>{e(c['hotkey'][:10])}…</code></div>") if c else \
                "<div class='v none'>No model beats the reference yet</div><div class=k>this slot's emission is burned</div>"
            out.append(f"<div class=card><div class=k>{e(task_id)} · {cat} (≤{budget:,} MACs/shot)</div>{body}"
                       f"{_history_svg(history, slot)}</div>")
    out.append("</div>")

    for task_id in TASKS:
        rows = [r for r in latest.get("submissions", []) if r["task"] == task_id]
        t = TASKS[task_id]
        out.append(f"<h2>{e(task_id)} <span class=tag>distance {t.distance}</span><span class=tag>{t.num_detectors} detectors</span></h2>")
        if not rows:
            out.append("<p class=mut>No submissions.</p>")
            continue
        out.append("<table><tr><th class=l>uid</th><th class=l>hotkey</th><th>MACs/shot</th><th>vs reference</th>"
                   "<th>wins</th><th>losses</th><th>p-value</th><th class=l>status</th></tr>")
        for r in sorted(rows, key=lambda r: -(r["improvement"] if r["improvement"] is not None else -9)):
            imp = r["improvement"]
            cls = "good" if r["eligible"] else ("bad" if imp is not None and imp < 0 else "mut")
            status = e(r["rejected"]) if r["rejected"] else (
                "eligible: " + ", ".join(r["eligible"]) if r["eligible"] else "not a significant improvement")
            pval = "–" if r["p_value"] is None else f"{r['p_value']:.1e}"
            macs = "–" if r["macs"] is None else f"{r['macs']:,}"
            out.append(f"<tr><td class=l>{r['uid']}</td><td class=l><code>{e(r['hotkey'][:12])}…</code></td>"
                       f"<td>{macs}</td>"
                       f"<td class={cls}>{_pct(imp)}</td><td>{r['wins'] if r['wins'] is not None else '–'}</td>"
                       f"<td>{r['losses'] if r['losses'] is not None else '–'}</td><td>{pval}</td>"
                       f"<td class='l mut'>{status}</td></tr>")
        out.append("</table>")

    weights = latest.get("weights", {})
    out.append("<h2>Weights this epoch</h2><table><tr><th class=l>recipient</th><th>share</th></tr>")
    for uid, w in sorted(weights.items(), key=lambda kv: -kv[1]):
        label = "burn (slots with no progress)" if int(uid) == BURN_UID else f"uid {uid}"
        out.append(f"<tr><td class=l>{label}</td><td>{100 * w:.1f}%</td></tr>")
    out.append("</table><footer>Every validator regenerates the same test data from the block hash, so any result here "
               "can be reproduced independently. Generated by the Syndrome validator.</footer></main></body></html>")
    return "".join(out)


def load_reports(directory: Path) -> list[dict]:
    reports = [json.loads(p.read_text()) for p in Path(directory).glob("*.json")]
    return sorted(reports, key=lambda r: (r.get("block") is None, r.get("block") or 0))


def write_leaderboard(reports_dir: Path, out: Path) -> Path:
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(render(load_reports(reports_dir)))
    return out
