"""Render the demo video from real run outputs (no mock data).

Inputs (produced by scripts/localnet_demo.py):
  runs/localnet_demo.log                    terminal output of the on-chain run
  runs/localnet/validator/leaderboard.html  the validator's leaderboard
  runs/localnet/chain_result.json           incentive read back from the chain

    python scripts/make_demo_video.py        # -> docs/demo/syndrome-demo.mp4

Needs Playwright's Chromium and ffmpeg.
"""

from __future__ import annotations

import html
import json
import re
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "demo"
WORK = ROOT / "runs" / "video"

SKIP = re.compile(r"mnemonic|write this|way to recover|help: once|e\[3J|generating new|created wallet|coldkey Type|"
                  r"hotkey Type|^\s+path\s|coldkey_ss58|^\s+(coldkey|hotkey)\s|retrying|^\s*$|manifest written|^\$ btcli")


def terminal_lines() -> list[str]:
    raw = (ROOT / "runs" / "localnet_demo.log").read_text().splitlines()
    out = []
    for line in raw:
        if SKIP.search(line):
            continue
        line = re.sub(r"/\S*/bin/python\S*", "python", line)
        line = line.replace(str(ROOT) + "/", "")
        line = re.sub(r"--model (\S+?)=(\S+?):\S+", r"--model \1=\2", line)
        if line.startswith("$ ") and len(line) > 150:
            line = line[:147] + "..."
        out.append(line)
    return out


def build_page() -> Path:
    lines = terminal_lines()
    chain = json.loads((ROOT / "runs" / "localnet" / "chain_result.json").read_text())
    board = (ROOT / "runs" / "localnet" / "validator" / "leaderboard.html").read_text()
    rows = "".join(
        f"<tr><td>{n['uid']}</td><td>{html.escape(n['wallet'])}</td><td class=r>{n['incentive']:.3f}</td></tr>"
        for n in chain["neurons"] if n["wallet"] != "validator")
    page = f"""<!DOCTYPE html><html><head><meta charset=utf-8>
<link rel=stylesheet href="https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400..700&family=Inter:wght@400;600&family=JetBrains+Mono:wght@400;600&display=swap">
<style>
*{{box-sizing:border-box}}body{{margin:0;width:1920px;height:1080px;overflow:hidden;background:#0E1726;color:#F4F6F8;font-family:Inter,sans-serif}}
.scene{{position:absolute;inset:0;opacity:0;transition:opacity .6s}}.scene.on{{opacity:1}}
.card{{display:flex;flex-direction:column;justify-content:center;padding:160px;gap:36px}}
h1{{font-family:'Space Grotesk';font-size:150px;margin:0;line-height:1}}h2{{font-family:'Space Grotesk';font-size:72px;margin:0}}
.eyebrow{{font-family:'JetBrains Mono';color:#3CCFC0;font-size:28px;letter-spacing:.06em;text-transform:uppercase}}
.lead{{font-size:44px;color:#B8C4D6;max-width:1500px;line-height:1.3;margin:0}}
#term{{position:absolute;left:96px;right:96px;top:150px;bottom:150px;background:#0A111D;border:2px solid #2A3A55;border-radius:14px;padding:28px 34px;
font-family:'JetBrains Mono';font-size:21px;line-height:1.45;color:#CFE3F0;white-space:pre;overflow:hidden;display:flex;flex-direction:column;justify-content:flex-end}}
#term .h{{color:#3CCFC0;font-weight:600}}#term .c{{color:#F2A94E}}#term .ok{{color:#7EE0A2}}
.cap{{position:absolute;left:96px;right:96px;top:60px;font-family:'Space Grotesk';font-size:40px;font-weight:600;white-space:nowrap;overflow:hidden}}
.sub{{position:absolute;left:96px;right:96px;bottom:52px;font-size:30px;color:#B8C4D6}}
#board{{position:absolute;left:96px;right:96px;top:150px;bottom:110px;border-radius:14px;overflow:hidden;border:2px solid #2A3A55;background:#fbfbfa}}
#board iframe{{width:100%;height:1800px;border:0;transition:transform 8s ease-in-out}}
table{{border-collapse:collapse;font-size:40px;width:1200px}}td{{padding:16px 28px;border-bottom:1px solid #2A3A55}}td.r{{text-align:right;font-family:'JetBrains Mono';color:#3CCFC0}}
</style></head><body>
<div class="scene card" id="s0"><div class=eyebrow>2026 Bittensor Global Hackathon · Track 1</div><h1>Syndrome</h1>
<p class=lead>A Bittensor subnet where miners compete to build better quantum error-correction decoders, scored against exact physics simulation.</p></div>
<div class="scene card" id="s1"><div class=eyebrow>How it works</div><h2>Validators simulate. Miners decode. The chain pays proven progress.</h2>
<p class=lead>Stim generates fresh surface-code experiments from the block hash, so the validator knows every right answer. Models must beat correlated PyMatching with p&nbsp;&lt;&nbsp;0.001, or that slot's emission is burned.</p></div>
<div class="scene" id="s2"><div class=cap id=cap></div><div id=term></div><div class=sub>Real output of scripts/localnet_demo.py on a local subtensor chain (official image), real wallets, real extrinsics.</div></div>
<div class="scene" id="s3"><div class=cap>The validator publishes a public leaderboard every epoch</div><div id=board><iframe id=bf srcdoc="{html.escape(board)}"></iframe></div></div>
<div class="scene card" id="s4"><div class=eyebrow>Read back from the chain after its epoch · netuid {chain['netuid']}</div><h2>On-chain incentive = validator weights</h2>
<table>{rows}</table><p class=lead style="font-size:32px">Burn to owner: nobody beat the reference on distance 5 yet. Clone, copycat and cheater: zero.</p></div>
<div class="scene card" id="s5"><div class=eyebrow>Syndrome</div><h2>−7.7% logical errors vs the strongest open-source decoder, on distance 3.</h2>
<p class=lead>Distance 5 is the open frontier, and the market pays whoever cracks it. Next: testnet deployment by Dec 22.</p></div>
<script>
const L={json.dumps(lines)};
const term=document.getElementById('term'),cap=document.getElementById('cap');
const caps=[[/wallets/,'1 · Wallets funded for owner, validator and five miners'],[/creates the Syndrome subnet/,'2 · The owner creates the Syndrome subnet'],
[/register the validator/,'3 · Validator and miners register; the validator stakes'],[/miners publish/,'4 · Miners commit models on-chain, including a cheater and a copycat'],
[/validator: one epoch/,'5 · Validator: fetch, check, evaluate on fresh data, set weights'],[/wait for the subnet/,'6 · The chain runs its epoch and computes incentive']];
function cls(l){{return l.startsWith('==>')?'h':l.startsWith('$ ')?'c':/committed|funded|netuid =|open, lite|  open$/.test(l)?'ok':''}}
function show(id){{document.querySelectorAll('.scene').forEach(s=>s.classList.toggle('on',s.id===id))}}
const sleep=ms=>new Promise(r=>setTimeout(r,ms));
(async()=>{{
 show('s0');await sleep(5500);show('s1');await sleep(9000);show('s2');
 for(const l of L){{for(const [re,t] of caps) if(re.test(l)) cap.textContent=t;
  const d=document.createElement('div');d.className=cls(l);d.textContent=l;term.appendChild(d);
  await sleep(l.startsWith('==>')?1400:l.startsWith('  ==')||l.startsWith('   uid')?500:330);}}
 await sleep(4000);show('s3');await sleep(1500);const bf=document.getElementById('bf');const h=bf.contentDocument.documentElement.scrollHeight;bf.style.transform='translateY(-'+Math.max(0,h-800)+'px)';await sleep(10500);
 show('s4');await sleep(8000);show('s5');await sleep(7000);document.title='done';
}})();
</script></body></html>"""
    WORK.mkdir(parents=True, exist_ok=True)
    path = WORK / "demo.html"
    path.write_text(page)
    return path


RECORD_JS = """
const {chromium}=require('playwright');
(async()=>{const b=await chromium.launch();
const ctx=await b.newContext({viewport:{width:1920,height:1080},recordVideo:{dir:process.argv[2],size:{width:1920,height:1080}}});
const p=await ctx.newPage();await p.goto('file://'+process.argv[3]);
await p.waitForFunction(()=>document.title==='done',null,{timeout:300000,polling:500});
await ctx.close();await b.close();})();
"""


def main() -> None:
    page = build_page()
    vids = WORK / "raw"
    shutil.rmtree(vids, ignore_errors=True)
    js = WORK / "record.js"
    js.write_text(RECORD_JS)
    subprocess.run(["node", str(js), str(vids), str(page)], check=True, cwd=ROOT)
    webm = next(vids.glob("*.webm"))
    OUT.mkdir(parents=True, exist_ok=True)
    mp4 = OUT / "syndrome-demo.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(webm), "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "28", "-preset", "slow", "-movflags", "+faststart", str(mp4)], check=True)
    print(f"wrote {mp4} ({mp4.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
