"""Self-contained HTML reports.

`call_report(call_dir)` writes report.html next to a scored call: score cards, a
timeline of who spoke when (with the caller's pauses and every failure marked),
the failures with a playable clip of each, the entity checks and the transcript.

`run_report(run_dir)` writes index.html and report.json for a folder of calls:
results per phone line and per scenario, and links to every call's page.
"""

from __future__ import annotations

import base64
import html
import json
from pathlib import Path

import numpy as np

from ..scoring.transcribe import clip_wav_bytes

CSS = """
:root{--bg:#fbfaf7;--card:#fff;--ink:#1d1c1a;--muted:#6b675f;--line:#e4e0d8;--caller:#2f6f8f;--agent:#b4693a;
--bad:#c0392b;--good:#2e7d4f;--warn:#b7862b;--pause:#2f6f8f33}
@media (prefers-color-scheme:dark){:root{--bg:#161513;--card:#201e1b;--ink:#ece8e1;--muted:#a39d92;--line:#3a3631;
--caller:#6fb3d6;--agent:#e0955f;--bad:#ef6b5e;--good:#5fbf86;--warn:#e0b45a;--pause:#6fb3d633}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",
"Noto Sans","Noto Sans Devanagari",sans-serif}main{max-width:1080px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:26px;margin:0 0 4px}h2{font-size:17px;margin:32px 0 10px}.sub{color:var(--muted);margin:0 0 20px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(150px,1fr));gap:10px}
.card{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:12px 14px}
.card .k{color:var(--muted);font-size:12.5px}.card .v{font-size:22px;font-weight:650;margin-top:2px}
.card .n{color:var(--muted);font-size:12px}.good{color:var(--good)}.bad{color:var(--bad)}.warn{color:var(--warn)}
.panel{background:var(--card);border:1px solid var(--line);border-radius:10px;padding:14px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{text-align:left;padding:7px 9px;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--muted);font-weight:600;font-size:12.5px}td.num,th.num{text-align:right;font-variant-numeric:tabular-nums}
.fail{display:grid;grid-template-columns:170px 1fr 300px;gap:12px;align-items:center;padding:10px 0;border-bottom:1px solid var(--line)}
.fail:last-child{border-bottom:0}.tag{display:inline-block;font-size:12.5px;font-weight:600;padding:2px 8px;border-radius:99px;
background:color-mix(in srgb,var(--bad) 14%,transparent);color:var(--bad)}audio{width:100%;height:34px}
.who{font-weight:650;font-size:12.5px;width:70px}.who.c{color:var(--caller)}.who.a{color:var(--agent)}
.t{color:var(--muted);font-variant-numeric:tabular-nums;width:60px}a{color:var(--caller)}
.legend{display:flex;gap:16px;flex-wrap:wrap;color:var(--muted);font-size:12.5px;margin-top:8px}
.legend i{display:inline-block;width:12px;height:12px;border-radius:3px;margin-right:5px;vertical-align:-2px}
@media (max-width:720px){.fail{grid-template-columns:1fr}}
"""


def _pct(x, invert=False):
    if x is None:
        return "–", ""
    cls = ("bad" if x >= 0.5 else "warn" if x > 0.1 else "good") if invert else \
          ("good" if x >= 0.9 else "warn" if x >= 0.6 else "bad")
    return f"{100 * x:.0f}%", cls


def _sec(x, slow=2.5):
    if x is None:
        return "–", ""
    return f"{x:.1f} s", ("good" if x <= 1.5 else "warn" if x <= slow else "bad")


def _card(k, v, cls="", note=""):
    return f'<div class="card"><div class="k">{k}</div><div class="v {cls}">{v}</div><div class="n">{note}</div></div>'


def _timeline(score: dict, width: int = 1040) -> str:
    dur = max(score["duration_s"], 1)
    sx = lambda t: 40 + (width - 60) * t / dur
    rows = []
    for t in score["caller_turns"]:
        color = "var(--caller)"
        rows.append(f'<rect x="{sx(t["start"]):.1f}" y="18" width="{max(1.5, sx(t["end"]) - sx(t["start"])):.1f}" height="18" rx="3" fill="{color}" opacity="{0.55 if t["kind"] != "respond" else 0.9}"><title>{html.escape(t["kind"])}: {html.escape(t["text"])}</title></rect>')
        for a, b in t.get("pauses", []):
            rows.append(f'<rect x="{sx(a):.1f}" y="18" width="{sx(b) - sx(a):.1f}" height="18" fill="var(--card)" stroke="var(--caller)" stroke-dasharray="2 2"><title>pause</title></rect>')
    for a in score["agent_turns"]:
        rows.append(f'<rect x="{sx(a["start"]):.1f}" y="48" width="{max(1.5, sx(a["end"]) - sx(a["start"])):.1f}" height="18" rx="3" fill="var(--agent)"><title>{html.escape(a["text"] or "")}</title></rect>')
    for i, f in enumerate(score["failures"]):
        if f["span"]:
            x = sx((f["span"][0] + f["span"][1]) / 2)
            rows.append(f'<a href="#f{i}"><polygon points="{x - 6:.1f},82 {x + 6:.1f},82 {x:.1f},72" fill="var(--bad)"><title>{html.escape(f["kind"])}</title></polygon></a>')
    ticks = "".join(f'<text x="{sx(t):.1f}" y="100" font-size="11" fill="var(--muted)" text-anchor="middle">{int(t)}s</text>'
                    for t in np.arange(0, dur + 0.1, 10 if dur > 60 else 5))
    labels = ('<text x="0" y="31" font-size="12" fill="var(--caller)">Caller</text>'
              '<text x="0" y="61" font-size="12" fill="var(--agent)">Agent</text>')
    return (f'<svg viewBox="0 0 {width} 106" width="100%" role="img" aria-label="Timeline of the call">'
            f'{labels}{"".join(rows)}{ticks}</svg>'
            '<div class="legend"><span><i style="background:var(--caller)"></i>caller speaking</span>'
            '<span><i style="border:1px dashed var(--caller)"></i>caller pausing mid-sentence</span>'
            '<span><i style="background:var(--agent)"></i>agent speaking</span>'
            '<span><i style="background:var(--bad)"></i>failure (click to jump)</span></div>')


def call_report(call_dir: str | Path) -> Path:
    call_dir = Path(call_dir)
    s = json.loads((call_dir / "score.json").read_text(encoding="utf-8"))
    tt, en, task = s["turn_taking"], s["entities"], s.get("task") or {}
    ts = task.get("task_success")
    cards = [
        _card("Task success", "–" if ts is None else ("Yes" if ts else "No"), "" if ts is None else ("good" if ts else "bad"),
              (f'judge: {"yes" if task.get("judge_success") else "no"}, entities: {"yes" if task.get("entities_ok") else "no"}'
               if "judge_success" in task else task.get("judge", "no judge run"))),
        _card("Entities right", *_pct(en["entity_success"]), f'{en["entities_expected"]} expected'),
        _card("Cut in during pause", *_pct(tt["false_cutoff_rate"], True), "lower is better"),
        _card("Stopped on 'haanji'", *_pct(tt["backchannel_stop_rate"], True), "lower is better"),
        _card("Yielded to barge-in", *_pct(tt["barge_in_success_rate"]),
              f'median {tt["barge_in_yield_p50_s"]:.2f} s' if tt["barge_in_yield_p50_s"] is not None else ""),
        _card("Reply time p50", *_sec(tt["latency_p50_s"])),
        _card("Reply time p95", *_sec(tt["latency_p95_s"], 4)),
    ]
    fails = []
    for i, f in enumerate(s["failures"]):
        player = ""
        if f["span"]:
            b64 = base64.b64encode(clip_wav_bytes(call_dir, f["span"][0], f["span"][1], pad=0.5)).decode()
            player = f'<audio controls preload="none" src="data:audio/wav;base64,{b64}"></audio>'
        when = f'{f["span"][0]:.1f}–{f["span"][1]:.1f} s' if f["span"] else ""
        fails.append(f'<div class="fail" id="f{i}"><div><span class="tag">{html.escape(f["kind"])}</span>'
                     f'<div class="t">{when}</div></div><div>{html.escape(f["detail"])}</div><div>{player}</div></div>')
    ents = "".join(
        f'<tr><td>{html.escape(e["entity"])}</td><td>{html.escape(e["truth"])}</td>'
        f'<td class="{ {"correct": "good", "wrong": "bad", "absent": "warn"}.get(e["status"], "")}">{e["status"]}</td>'
        f'<td>{html.escape(e["agent_said"])}</td></tr>' for e in s["entity_details"])
    lines = sorted([(t["start"], "c", "Caller", t["text"] + ("" if t["kind"] == "respond" else f'  ({t["kind"].replace("_", "-")})'))
                    for t in s["caller_turns"]] + [(a["start"], "a", "Agent", a["text"] or "…") for a in s["agent_turns"]])
    transcript = "".join(f'<tr><td class="t">{t:.1f}</td><td class="who {c}">{w}</td><td>{html.escape(x)}</td></tr>'
                         for t, c, w, x in lines)
    crit = "".join(f'<tr><td>{"✓" if c["met"] else "✗"}</td><td>{html.escape(c["criterion"])}</td><td>{html.escape(c["reason"])}</td></tr>'
                   for c in task.get("criteria", []))
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(s["title"])} · VaaniTurn</title><style>{CSS}</style></head><body><main>
<h1>{html.escape(s["title"])}</h1>
<p class="sub">Scenario <b>{html.escape(s["scenario"])}</b> · seed {s["seed"]} · phone line <b>{html.escape(s["phone_line"])}</b> ·
{s["duration_s"]:.0f} s · caller voice {html.escape(s.get("caller_voice") or "")} · {html.escape(s.get("connector") or "")}</p>
<div class="cards">{"".join(cards)}</div>
<h2>Timeline</h2><div class="panel">{_timeline(s)}<p style="margin:10px 0 0"><audio controls preload="none" src="call.wav"></audio></p></div>
<h2>Failures ({len(s["failures"])})</h2><div class="panel">{"".join(fails) or "<p>None found.</p>"}</div>
<h2>Entities</h2><div class="panel"><table><tr><th>Entity</th><th>Truth</th><th>Result</th><th>What the agent said</th></tr>{ents}</table></div>
{f'<h2>Task success criteria</h2><div class="panel"><table><tr><th></th><th>Criterion</th><th>Judge</th></tr>{crit}</table></div>' if crit else ''}
<h2>Transcript</h2><div class="panel"><table>{transcript}</table>
<p class="sub" style="margin-top:8px">Caller lines are the script; agent lines are transcribed by Whisper and may contain recognition errors.</p></div>
</main></body></html>"""
    out = call_dir / "report.html"
    out.write_text(page, encoding="utf-8")
    return out


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


def aggregate(scores: list[dict]) -> dict:
    lat = [x for s in scores for x in _latencies(s)]
    tasks = [s["task"]["task_success"] for s in scores if s.get("task") and "task_success" in s["task"]]
    ents = [e for s in scores for e in s["entity_details"] if e["expected"] and e["status"] != "excluded"]
    return {
        "calls": len(scores),
        "task_success_rate": round(float(np.mean(tasks)), 3) if tasks else None,
        "entity_success": round(float(np.mean([e["status"] == "correct" for e in ents])), 3) if ents else None,
        "false_cutoff_rate": _r(_mean([s["turn_taking"]["false_cutoff_rate"] for s in scores])),
        "backchannel_stop_rate": _r(_mean([s["turn_taking"]["backchannel_stop_rate"] for s in scores])),
        "barge_in_success_rate": _r(_mean([s["turn_taking"]["barge_in_success_rate"] for s in scores])),
        "latency_p50_s": _r(float(np.percentile(lat, 50))) if lat else None,
        "latency_p95_s": _r(float(np.percentile(lat, 95))) if lat else None,
        "failures": sum(len(s["failures"]) for s in scores),
    }


def _latencies(s):
    # turn-level latencies are not stored separately; recover them from the agent/caller turn timings
    out = []
    starts = sorted(a["start"] for a in s["agent_turns"])
    resp = [t for t in s["caller_turns"] if t["kind"] == "respond"]
    for i, t in enumerate(resp):
        nxt = resp[i + 1]["start"] if i + 1 < len(resp) else 1e9
        after = [a for a in starts if t["end"] <= a < nxt]
        if after:
            out.append(after[0] - t["end"])
    return out


def _r(x):
    return None if x is None else round(x, 3)


def run_report(run_dir: str | Path, title: str = "VaaniTurn run") -> Path:
    run_dir = Path(run_dir)
    scores = []
    for p in sorted(run_dir.rglob("score.json")):
        s = json.loads(p.read_text(encoding="utf-8"))
        s["_dir"] = str(p.parent.relative_to(run_dir))
        scores.append(s)
    overall = aggregate(scores)
    by_line = {k: aggregate([s for s in scores if s["phone_line"] == k]) for k in sorted({s["phone_line"] for s in scores})}
    by_sc = {k: aggregate([s for s in scores if s["scenario"] == k]) for k in sorted({s["scenario"] for s in scores})}
    (run_dir / "report.json").write_text(json.dumps({"overall": overall, "by_phone_line": by_line, "by_scenario": by_sc,
                                                     "calls": [{k: v for k, v in s.items() if k in ("scenario", "seed", "phone_line", "turn_taking", "entities", "_dir")} | {"task_success": (s.get("task") or {}).get("task_success")} for s in scores]},
                                                    ensure_ascii=False, indent=2))
    cols = [("task_success_rate", "Task success", False), ("entity_success", "Entities right", False),
            ("false_cutoff_rate", "Cut in on pause", True), ("backchannel_stop_rate", "Stopped on haanji", True),
            ("barge_in_success_rate", "Yielded to barge-in", False), ("latency_p50_s", "Reply p50", None),
            ("latency_p95_s", "Reply p95", None), ("failures", "Failures", None)]

    def table(groups: dict, label: str) -> str:
        head = f"<tr><th>{label}</th><th class='num'>Calls</th>" + "".join(f"<th class='num'>{c[1]}</th>" for c in cols) + "</tr>"
        body = ""
        for name, a in groups.items():
            cells = ""
            for key, _, inv in cols:
                v = a[key]
                if key.startswith("latency"):
                    txt, cls = _sec(v, 2.5 if key.endswith("p50_s") else 4)
                elif key == "failures":
                    txt, cls = str(v), ""
                else:
                    txt, cls = _pct(v, bool(inv))
                cells += f"<td class='num {cls}'>{txt}</td>"
            body += f"<tr><td>{html.escape(name)}</td><td class='num'>{a['calls']}</td>{cells}</tr>"
        return f"<div class='panel'><table>{head}{body}</table></div>"

    calls = "".join(
        f"<tr><td><a href='{html.escape(s['_dir'])}/report.html'>{html.escape(s['scenario'])}</a></td><td>{html.escape(s['phone_line'])}</td>"
        f"<td class='num'>{s['seed']}</td><td class='num'>{len(s['failures'])}</td>"
        f"<td>{html.escape(', '.join(sorted({f['kind'] for f in s['failures']})))}</td></tr>" for s in scores)
    o = overall
    cards = "".join([
        _card("Task success", *_pct(o["task_success_rate"])), _card("Entities right", *_pct(o["entity_success"])),
        _card("Cut in during pause", *_pct(o["false_cutoff_rate"], True)), _card("Stopped on 'haanji'", *_pct(o["backchannel_stop_rate"], True)),
        _card("Yielded to barge-in", *_pct(o["barge_in_success_rate"])), _card("Reply time p50", *_sec(o["latency_p50_s"])),
        _card("Reply time p95", *_sec(o["latency_p95_s"], 4))])
    page = f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body><main>
<h1>{html.escape(title)}</h1><p class="sub">{o['calls']} calls · {o['failures']} failures found</p>
<div class="cards">{cards}</div>
<h2>By phone line</h2>{table(by_line, "Phone line")}
<h2>By scenario</h2>{table(by_sc, "Scenario")}
<h2>Every call</h2><div class="panel"><table><tr><th>Scenario</th><th>Phone line</th><th class="num">Seed</th><th class="num">Failures</th><th>Kinds</th></tr>{calls}</table></div>
</main></body></html>"""
    out = run_dir / "index.html"
    out.write_text(page, encoding="utf-8")
    return out
