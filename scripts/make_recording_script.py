"""Write docs/RECORDING_SCRIPT.md: every caller line to record, with its file name."""

import sys
from pathlib import Path

from vaaniturn.caller import load_scenarios
from vaaniturn.caller.recorded import script_line

ids = sys.argv[1:] or ["emi_reminder", "kyc_address", "otp_verification"]
scs = load_scenarios("scenarios")
out = ["# Recording script: be the VaaniTurn caller", "",
       "Read each line the way you would on a real phone call. Record each line as its own file and name it",
       "exactly as shown (any phone voice-memo format is fine: .m4a, .wav, .mp3).", "",
       "**How to record:** a quiet room, phone about 15 cm from your mouth, normal speaking volume.",
       "Start the recording, wait one second, say the line, wait one second, stop.", "",
       "**Numbers:** say the digits one by one, in Hindi or English, however you naturally would (\"nine eight four five\" or",
       "\"नौ आठ चार पाँच\"). Where it says *(pause)*, actually pause: that hesitation is what we are testing.", "",
       "**Backchannels and interruptions** are short: say them as if you are reacting while the agent is still talking.", "",
       "Put all the files in one folder (for example `recordings/sai/`) and tell Claude where it is.", ""]
for sid in ids:
    sc = scs[sid]
    out += [f"## {sc.title}", "", f"*Who you are:* {sc.persona.name}, {sc.persona.city}, {sc.persona.style}. "
            f"*What you want:* {sc.caller_goal}", "", "| # | File name | Say this | When |", "| :-- | :-- | :-- | :-- |"]
    for i, b in enumerate(sc.beats, 1):
        when = {"respond": "your turn", "backchannel": "while the agent is talking", "barge_in": "interrupt the agent"}[b.kind]
        out.append(f"| {i} | `{sc.id}__{b.id}.m4a` | {script_line(b.say[0], sc)} | {when} |")
    out.append("")
out += ["Lines use a woman's verb forms (बोल रही हूँ, कर दूँगी). If a man records, just say them naturally",
        "(बोल रहा हूँ, कर दूँगा); the scoring does not depend on it.", ""]
Path("docs/RECORDING_SCRIPT.md").write_text("\n".join(out), encoding="utf-8")
print("wrote docs/RECORDING_SCRIPT.md")
