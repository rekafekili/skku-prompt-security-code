"""Deterministic Korean particle (josa) selection based on Hangul syllable arithmetic.

Pilot code for the Round 2 review (throwaway). No external dependencies.
"""

HANGUL_BASE = 0xAC00
HANGUL_LAST = 0xD7A3
JONG_RIEUL = 8  # ㄹ

# (form after a consonant-final syllable, form after a vowel-final syllable)
JOSA_PAIRS = {
    "subj": ("이", "가"),
    "topic": ("은", "는"),
    "obj": ("을", "를"),
    "with": ("과", "와"),
    "with_colloq": ("이랑", "랑"),
    "or": ("이나", "나"),
    "voc": ("아", "야"),
    "copula_polite": ("이에요", "예요"),
    "copula": ("이다", "다"),
    "dir": ("으로", "로"),  # special: ㄹ-final takes 로
}

# every surface form -> slot name, longest first for greedy matching
_FORMS = sorted(
    ((form, slot) for slot, pair in JOSA_PAIRS.items() for form in pair),
    key=lambda x: -len(x[0]),
)


def jongseong(ch: str):
    """Return the final-consonant index (0 = none) of a Hangul syllable, or None if not Hangul."""
    code = ord(ch)
    if HANGUL_BASE <= code <= HANGUL_LAST:
        return (code - HANGUL_BASE) % 28
    return None


def batchim_class(word: str) -> str:
    """'none' (vowel-final), 'rieul' (ㄹ-final), 'other' (other consonant-final), 'unknown'."""
    j = jongseong(word[-1])
    if j is None:
        return "unknown"
    if j == 0:
        return "none"
    if j == JONG_RIEUL:
        return "rieul"
    return "other"


def choose(slot: str, word: str) -> str:
    with_c, without_c = JOSA_PAIRS[slot]
    cls = batchim_class(word)
    if slot == "dir":
        return without_c if cls in ("none", "rieul") else with_c
    return without_c if cls == "none" else with_c


def match_josa(text: str, pos: int):
    """Return (form, slot) of the particle starting at text[pos], or None."""
    for form, slot in _FORMS:
        if text.startswith(form, pos):
            return form, slot
    return None


def replace_with_correction(text: str, mapping: dict) -> str:
    """Replace each key with its value and re-select the particle that directly follows."""
    # longest keys first so that '홍길동' wins over '길동'
    keys = sorted(mapping, key=len, reverse=True)
    out, i = [], 0
    while i < len(text):
        for k in keys:
            if text.startswith(k, i):
                new = mapping[k]
                out.append(new)
                i += len(k)
                m = match_josa(text, i)
                if m:
                    form, slot = m
                    out.append(choose(slot, new))
                    i += len(form)
                break
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def replace_naive(text: str, mapping: dict) -> str:
    for k in sorted(mapping, key=len, reverse=True):
        text = text.replace(k, mapping[k])
    return text
