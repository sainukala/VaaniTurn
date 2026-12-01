"""Recognise entities (digit strings, amounts, names) in a transcript, however the ASR spelled them.

Speech recognisers write the same spoken number many ways in Hindi: "560034",
"पाँच छह शून्य शून्य तीन चार", "पांच छे जीरो...", "फाइव सिक्स double zero...". These
helpers turn all of them back into digits so they can be compared with the ground
truth. Used to check the caller's own voice now, and to score agents in week 4.

Note: a few variants are ordinary words in other contexts ("साथ" also means
"with"). That is harmless when checking a short number phrase; the week 4 scorer
will only look inside the stretch of the agent's reply that reads the entity back.
"""

from __future__ import annotations

import re
import unicodedata

from ..caller.numbers import EN_0_19, EN_DIGITS, EN_TENS, HI_0_99

HI_VALUE = {w.replace("़", ""): i for i, w in enumerate(HI_0_99)} | {"पांच": 5, "छे": 6, "छः": 6, "साथ": 7, "बारे": 12}
EN_VALUE = {w: i for i, w in enumerate(EN_0_19)} | {w: 10 * i for i, w in enumerate(EN_TENS) if w != "_"}
SCALE = {"सौ": 100, "सो": 100, "हज़ार": 1000, "हजार": 1000, "लाख": 100000, "hundred": 100, "thousand": 1000, "lakh": 100000}
DIGIT_WORD = {w.replace("़", ""): str(i) for i, w in enumerate(HI_0_99[:10])} | {w: str(i) for i, w in enumerate(EN_DIGITS)}
# How Whisper actually spells spoken digits: Hindi spelling variants, and English digit words
# written in Devanagari ("टू", "फाइव"). Nukta is stripped before lookup.
DIGIT_VARIANTS = {
    "0": "शून्य शुन्य शून्या शूनिय शूनय शोन्य सुन्य जीरो जिरो जेरो जरो",
    "1": "इक वन",
    "2": "दू टू ट्रो टु",
    "3": "तीम थ्री त्री",
    "4": "फोर फॉर",
    "5": "पांच पाच फाइव फाईव फव",
    "6": "छः छे छै सिक्स",
    "7": "साथ सेवन सेवेन सिवन",
    "8": "आट आथ आत एट",
    "9": "नो नाइन नाईन",
}
for _d, _words in DIGIT_VARIANTS.items():
    DIGIT_WORD.update({w: _d for w in _words.split()})
REPEAT = {"double": 2, "डबल": 2, "दबल": 2, "दूबल": 2, "triple": 3, "ट्रिपल": 3}
DEVANAGARI_DIGITS = {ord("०") + i: str(i) for i in range(10)}


def tokens(text: str) -> list[str]:
    text = unicodedata.normalize("NFC", text).translate(DEVANAGARI_DIGITS).lower().replace("़", "")
    # Devanagari vowel signs are not \w, so split on spaces and punctuation instead of on \w
    text = re.sub(r"(?<=\d),(?=\d{3})", "", text)
    text = re.sub(r"[.,!?;:\u0964\u0965\"'()\-]", " ", text)
    return re.findall(r"\d+|[^\s\d]+", text)


def digit_string(text: str) -> str:
    out, toks, i = [], tokens(text), 0
    while i < len(toks):
        t = toks[i]
        if t.isdigit():
            out.append(t)
        elif t in REPEAT and i + 1 < len(toks) and (toks[i + 1] in DIGIT_WORD or toks[i + 1].isdigit()):
            nxt = toks[i + 1]
            out.append((nxt if nxt.isdigit() else DIGIT_WORD[nxt]) * REPEAT[t])
            i += 1
        elif t in DIGIT_WORD:
            out.append(DIGIT_WORD[t])
        i += 1
    return "".join(out)


def numbers_in(text: str) -> set[int]:
    """Every number heard, as digits or as Hindi / English number words."""
    found, total, cur, seen = set(), 0, 0, False
    for t in tokens(text) + ["."]:
        if t.isdigit():
            found.add(int(t))
        elif t in HI_VALUE or t in EN_VALUE:
            cur += HI_VALUE.get(t, EN_VALUE.get(t, 0)) if t in HI_VALUE else EN_VALUE[t]
            seen = True
        elif t in SCALE and seen or t in SCALE and cur:
            if SCALE[t] == 100:
                cur = max(cur, 1) * 100
            else:
                total += max(cur, 1) * SCALE[t]
                cur = 0
            seen = True
        else:
            if seen:
                found.add(total + cur)
            total, cur, seen = 0, 0, False
    joined = "".join(re.findall(r"\d+", text.replace(",", "")))
    if joined:
        found.add(int(joined))
    return found


def judge(typ: str, truth: str, heard: str) -> bool:
    if typ in {"pincode", "phone", "otp", "account_last4"}:
        return truth in digit_string(heard)
    if typ == "amount_inr":
        return int(truth) in numbers_in(heard)
    return truth.replace(" ", "") in heard.replace(" ", "")




DIGIT_LENGTH = {"pincode": 6, "phone": 10, "otp": 6, "account_last4": 4}


def readback(typ: str, truth: str, text: str) -> str:
    """How an agent's reply treats an entity: "correct", "wrong" (it read back a different value) or "absent".

    Digits: the truth appearing anywhere in the reply's digit string is correct; otherwise any run of
    at least that many digits counts as a wrong read-back. Amounts: the exact amount is correct; another
    amount within a factor of two of it is a wrong read-back (e.g. 15,000 for 15,300).
    """
    if typ in DIGIT_LENGTH:
        digits = digit_string(text)
        if truth in digits:
            return "correct"
        return "wrong" if len(digits) >= max(3, len(truth) - 1) else "absent"
    if typ == "amount_inr":
        nums = numbers_in(text)
        value = int(truth)
        if value in nums:
            return "correct"
        return "wrong" if any(value / 2 <= n <= value * 2 and n != value for n in nums) else "absent"
    if typ == "name":
        return "correct" if truth.replace(" ", "") in text.replace(" ", "") else "absent"
    return "absent"
