"""Make a tiny Hindi-English demo set with macOS's built-in voices (no downloads).

Writes data/demo_hinglish/ in Calibrate's layout (stt.csv + audios/). Only for
listening to the simulator and smoke tests: these are clean TTS voices, so the
real WER check uses public recordings of people (see scripts/wer_drop.py).
Apple's voices are for personal use, so these clips are not committed to the repo.
"""

import csv
import subprocess
import sys
from pathlib import Path

LINES = [
    ("pincode", "मेरा पिनकोड है पाँच सौ साठ zero zero three four."),
    ("emi", "हाँ जी, मेरी EMI पंद्रह हज़ार तीन सौ रुपये की है, next Monday तक pay कर दूँगा."),
    ("phone", "मेरा number लिख लीजिए, nine eight four five, ek second, six two one zero seven three."),
    ("address", "Address update करना है, flat number बारह, Indiranagar, Bangalore."),
    ("refund", "Order का refund अभी तक नहीं आया, amount था दो हज़ार चार सौ निन्यानवे रुपये."),
]
BOT = "Namaste, main aapki kaise madad kar sakta hoon? Kripya apna registered mobile number batayein."

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data/demo_hinglish")
(out / "audios").mkdir(parents=True, exist_ok=True)


def speak(text: str, voice: str, wav: Path) -> None:
    aiff = wav.with_suffix(".aiff")
    subprocess.run(["say", "-v", voice, "-o", str(aiff), text], check=True)
    subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(aiff), "-ar", "16000", "-ac", "1", str(wav)], check=True)
    aiff.unlink()


with open(out / "stt.csv", "w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["id", "text"])
    for cid, text in LINES:
        speak(text, "Lekha", out / "audios" / f"{cid}.wav")
        w.writerow([cid, text])
speak(BOT, "Rishi", out / "bot_prompt.wav")
print(f"wrote {out}")
