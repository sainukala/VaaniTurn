"""Say numbers the way Indian callers do, so entities can be tested in every style.

The same phone number is spoken digit by digit in Hindi ("नौ आठ चार पाँच"), in
English ("nine eight four five"), or mixed, often with a small pause between
groups. Amounts are spoken as Hindi words ("पंद्रह हज़ार तीन सौ") or English
("fifteen thousand three hundred"). The ground truth always stays the digits.
"""

from __future__ import annotations

import random

HI_0_99 = (
    "शून्य एक दो तीन चार पाँच छह सात आठ नौ दस ग्यारह बारह तेरह चौदह पंद्रह सोलह सत्रह अठारह उन्नीस "
    "बीस इक्कीस बाईस तेईस चौबीस पच्चीस छब्बीस सत्ताईस अट्ठाईस उनतीस तीस इकतीस बत्तीस तैंतीस चौंतीस पैंतीस छत्तीस सैंतीस अड़तीस उनतालीस "
    "चालीस इकतालीस बयालीस तैंतालीस चौवालीस पैंतालीस छियालीस सैंतालीस अड़तालीस उनचास पचास "
    "इक्यावन बावन तिरपन चौवन पचपन छप्पन सत्तावन अट्ठावन उनसठ साठ इकसठ बासठ तिरसठ चौंसठ पैंसठ छियासठ सड़सठ अड़सठ उनहत्तर सत्तर "
    "इकहत्तर बहत्तर तिहत्तर चौहत्तर पचहत्तर छिहत्तर सतहत्तर अठहत्तर उनासी अस्सी "
    "इक्यासी बयासी तिरासी चौरासी पचासी छियासी सत्तासी अट्ठासी नवासी नब्बे इक्यानवे बानवे तिरानवे चौरानवे पचानवे छियानवे सत्तानवे अट्ठानवे निन्यानवे"
).split()
assert len(HI_0_99) == 100

HI_DIGITS = HI_0_99[:10]
EN_DIGITS = "zero one two three four five six seven eight nine".split()
EN_0_19 = ("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
           "sixteen seventeen eighteen nineteen").split()
EN_TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def hindi_words(n: int) -> str:
    """15300 -> 'पंद्रह हज़ार तीन सौ'. Supports 0 to 99,99,99,999 (Indian grouping)."""
    if n < 0:
        raise ValueError("negative")
    if n < 100:
        return HI_0_99[n]
    parts = []
    for unit, name in ((10**7, "करोड़"), (10**5, "लाख"), (1000, "हज़ार"), (100, "सौ")):
        q, n = divmod(n, unit)
        if q:
            parts.append(f"{hindi_words(q)} {name}")
    if n:
        parts.append(HI_0_99[n])
    return " ".join(parts)


def english_words(n: int) -> str:
    """15300 -> 'fifteen thousand three hundred' (western grouping, what callers say in English)."""
    if n < 20:
        return EN_0_19[n]
    if n < 100:
        return EN_TENS[n // 10] + (f" {EN_0_19[n % 10]}" if n % 10 else "")
    if n < 1000:
        h, r = divmod(n, 100)
        return f"{EN_0_19[h]} hundred" + (f" {english_words(r)}" if r else "")
    for unit, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= unit:
            q, r = divmod(n, unit)
            return f"{english_words(q)} {name}" + (f" {english_words(r)}" if r else "")
    raise AssertionError


DIGIT_STYLES = ("hi", "en", "mixed")
PAUSE = "<pause={:.2f}>"


def speak_digits(digits: str, style: str = "hi", group: int = 0, group_pause: float = 0.0,
                 rng: random.Random | None = None) -> str:
    """'560034' -> 'पाँच छह शून्य शून्य तीन चार'. `group` digits per chunk with a pause marker between.

    Callers say 'double' / 'triple' for repeats in English; set style 'en' and the
    string 'double'/'triple' is used for runs of 2 and 3 identical digits.
    """
    rng = rng or random.Random(0)
    digits = "".join(c for c in digits if c.isdigit())
    words: list[str] = []
    i = 0
    while i < len(digits):
        d = int(digits[i])
        run = 1
        while i + run < len(digits) and digits[i + run] == digits[i]:
            run += 1
        use_en = style == "en" or (style == "mixed" and rng.random() < 0.5)
        if use_en and run in (2, 3):
            words.append(("double " if run == 2 else "triple ") + EN_DIGITS[d])
            i += run
            continue
        words.append(EN_DIGITS[d] if use_en else HI_DIGITS[d])
        i += 1
    if group:
        chunks = [" ".join(words[j:j + group]) for j in range(0, len(words), group)]
        sep = f" {PAUSE.format(group_pause)} " if group_pause else " , "
        return sep.join(chunks)
    return " ".join(words)


def speak_amount(value: int, style: str = "hi") -> str:
    return hindi_words(value) if style == "hi" else english_words(value)
