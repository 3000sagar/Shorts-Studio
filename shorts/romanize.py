"""Small, dependency-free Devanagari to Roman Hindi transliterator."""
from __future__ import annotations

import re
import unicodedata


_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu",
    "ऋ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
}
_MATRA = {
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu", "ृ": "ri",
    "े": "e", "ै": "ai", "ो": "o", "ौ": "au",
}
_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ढ": "dh", "ण": "n",
    "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "व": "v", "श": "sh",
    "ष": "sh", "स": "s", "ह": "h", "ळ": "l",
}
_NUKTA = {"क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f"}
_COMMON = {
    "क्या": "kya", "क्यों": "kyon", "तुम": "tum", "तू": "tu", "मैं": "main",
    "है": "hai", "हैं": "hain", "हो": "ho", "हूँ": "hoon", "हूं": "hun",
    "नहीं": "nahi", "नही": "nahi", "और": "aur", "भाई": "bhai", "मुझे": "mujhe",
    "कर": "kar", "करो": "karo", "करना": "karna", "करने": "karne", "करते": "karte",
    "रहे": "rahe", "रहा": "raha", "रही": "rahi", "रहें": "rahen", "हुआ": "hua",
    "की": "ki", "थी": "thi", "थे": "the", "दी": "di", "जी": "ji", "भी": "bhi",
    "लिया": "liya", "जिया": "jiya", "कमी": "kami", "पैसे": "paise", "पैसा": "paisa",
    "अच्छा": "achha", "अच्छे": "achhe", "बहुत": "bahut", "वो": "wo", "ये": "ye",
    "मेरा": "mera", "मेरी": "meri", "मेरे": "mere", "तेरा": "tera", "तेरी": "teri",
    "तेरे": "tere", "तुम्हारा": "tumhara", "तुम्हारी": "tumhari", "जाओ": "jao",
    "आगे": "aage", "जल्दी": "jaldi", "थोड़ा": "thoda", "थोड़े": "thode",
    "जीटीए": "GTA", "जीटीए6": "GTA6", "ग्रैंड": "grand", "थेफ्ट": "theft",
    "ऑटो": "auto", "गाड़ी": "gaadi", "लड़का": "ladka", "बंदा": "banda",
    "कहा": "kaha", "किया": "kiya", "करूँ": "karun", "करूं": "karun",
}


def _romanize_word(word: str) -> str:
    start, end = 0, len(word)
    while start < end and unicodedata.category(word[start])[0] not in "LMN":
        start += 1
    while end > start and unicodedata.category(word[end - 1])[0] not in "LMN":
        end -= 1
    prefix, core, suffix = word[:start], word[start:end], word[end:]
    if core in _COMMON:
        return prefix + _COMMON[core] + suffix

    out: list[str] = []
    last_consonant: int | None = None
    i = 0
    while i < len(core):
        ch = core[i]
        if ch in _CONSONANTS:
            out.append(_CONSONANTS[ch] + "a")
            last_consonant = len(out) - 1
        elif ch == "़" and last_consonant is not None:
            previous = core[i - 1] if i else ""
            if previous in _NUKTA:
                out[last_consonant] = _NUKTA[previous] + "a"
        elif ch in _MATRA and last_consonant is not None:
            base = out[last_consonant]
            out[last_consonant] = base[:-1] + _MATRA[ch]
            last_consonant = None
        elif ch == "्" and last_consonant is not None:
            out[last_consonant] = out[last_consonant][:-1]
            last_consonant = None
        elif ch in _VOWELS:
            out.append(_VOWELS[ch])
            last_consonant = None
        elif ch in ("ं", "ँ"):
            out.append("n")
            last_consonant = None
        elif ch == "ः":
            out.append("h")
            last_consonant = None
        elif ch in ("\u200c", "\u200d"):
            pass
        else:
            out.append(ch)
            last_consonant = None
        i += 1

    roman = "".join(out)
    # Hindi normally drops the inherent vowel at the end of a word. Keep
    # explicit long-vowel signs (for example, the aa in लाया) intact.
    if last_consonant is not None and out[last_consonant].endswith("a") and len(roman) > 1:
        roman = roman[:-1]
    return prefix + roman + suffix


def romanize_hindi(text: str) -> str:
    """Render Hindi speech in Roman letters while preserving other scripts."""
    parts = re.split(r"([\s]+)", str(text))
    return "".join(_romanize_word(part) if part and not part.isspace() else part for part in parts)
