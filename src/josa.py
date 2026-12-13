"""Constant-time O(1) Unicode Hangul syllable coda arithmetic and particle (josa) selection.

Implements Section 4.1 (Equations 5-6 and Table 2) of:
  "Reversible Pseudonymization for Korean Prompts:
   Particle Agreement and Alias-Resilient Restoration" (Team PT11, SKKU).
"""

from typing import Dict, List, Literal, Optional, Tuple

HANGUL_BASE: int = 0xAC00
HANGUL_LAST: int = 0xD7A3
JONG_RIEUL: int = 8  # Final liquid coda 'ㄹ'

CodaClass = Literal["none", "rieul", "other", "unknown"]

# 10 high-frequency Korean allomorphic particle & copula slots (Table 2):
# Tuple layout: (form after consonant coda, form after vowel / no coda)
JOSA_PAIRS: Dict[str, Tuple[str, str]] = {
    "subj": ("이", "가"),             # Nominative [NOM]
    "topic": ("은", "는"),            # Topic [TOP]
    "obj": ("을", "를"),              # Accusative [ACC]
    "with": ("과", "와"),             # Comitative [COM]
    "with_colloq": ("이랑", "랑"),    # Colloquial Comitative
    "or": ("이나", "나"),             # Disjunctive [DISJ]
    "voc": ("아", "야"),              # Vocative [VOC]
    "copula_polite": ("이에요", "예요"),  # Polite Copula [COP]
    "copula": ("이다", "다"),         # Declarative Copula
    "dir": ("으로", "로"),            # Directional [DIR]: 'ㄹ' (j=8) takes '로'
}

# Greedy longest-surface-form table so '이에요'/'이랑'/'이나'/'으로' match before '이'/'로'
SORTED_SURFACE_FORMS: List[Tuple[str, str]] = sorted(
    ((form, slot) for slot, pair in JOSA_PAIRS.items() for form in pair),
    key=lambda item: -len(item[0]),
)


def jongseong(ch: str) -> Optional[int]:
    """Return the Unicode Hangul final-consonant (coda) index in [0, 27], or None."""
    if not ch:
        return None
    code = ord(ch)
    if HANGUL_BASE <= code <= HANGUL_LAST:
        return (code - HANGUL_BASE) % 28
    return None


def batchim_class(word: str) -> CodaClass:
    """Partition a Korean stem into {'none', 'rieul', 'other', 'unknown'} in O(1) time."""
    if not word:
        return "unknown"
    j = jongseong(word[-1])
    if j is None:
        return "unknown"
    if j == 0:
        return "none"
    if j == JONG_RIEUL:
        return "rieul"
    return "other"


def choose_josa(slot: str, stem: str) -> str:
    """Select the phonologically licensed particle allomorph for `stem` in O(1) time."""
    with_coda, without_coda = JOSA_PAIRS[slot]
    cls = batchim_class(stem)
    if slot == "dir":
        return without_coda if cls in ("none", "rieul") else with_coda
    return without_coda if cls == "none" else with_coda


def match_josa(text: str, pos: int) -> Optional[Tuple[str, str]]:
    """Return (surface_form, slot_id) of the particle starting at `text[pos]`, or None."""
    for form, slot in SORTED_SURFACE_FORMS:
        if text.startswith(form, pos):
            return form, slot
    return None
