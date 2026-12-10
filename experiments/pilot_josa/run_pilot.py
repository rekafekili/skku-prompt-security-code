"""Pilot: how often does pseudonymization break Korean particles, and which strategy prevents it?

Strategies
  S0 naive      : swap the entity string, keep the original particle
  S1 correct    : swap, then re-select the particle by batchim (josa.py)
  S2 matched    : choose a surrogate whose batchim class equals the original, then naive swap
  S3 suffix     : (organizations only) keep the generic suffix (전자/은행/...), swap the head

Directions
  send    : original prompt -> pseudonymized prompt (what the external LLM sees)
  restore : simulated LLM reply written with the surrogate -> restored reply (what the user sees)

All data is synthetic. Names are built from common syllables; organizations are fictional heads +
generic suffixes. Run: python3 -I run_pilot.py
"""
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from josa import JOSA_PAIRS, batchim_class, choose, replace_naive, replace_with_correction  # noqa: E402

SEED = 20261121
N = 3000

SURNAMES = list("김이박최정강조윤장임한오서신권황안송류홍")
GIVEN = [
    # vowel-final
    "지아", "민서", "서아", "하준", "도윤", "예서", "수아", "지우", "하은", "시우",
    "유나", "채아", "민재", "서준", "주아", "다희", "은비", "소이", "지호", "태희",
    # ㄹ-final
    "하늘", "보람", "슬", "다솔", "예솔", "한결", "가을", "은별", "샛별", "아름",
    # other consonant-final
    "민준", "서진", "지훈", "현우", "예린", "수민", "도현", "유진", "건우", "서연",
    "준영", "지민", "승현", "태민", "가온", "하린", "은정", "성민", "동혁", "재석",
]

# fictional heads + generic suffixes (suffix-preserving strategy keeps the suffix)
ORG_HEADS = ["한빛", "새솔", "누리", "다온", "미르", "가람", "해솔", "온결", "라온", "별무리",
             "푸른", "단비", "아라", "늘봄", "도담", "마루", "벼리", "타래", "윤슬", "하람"]
ORG_SUFFIXES = ["전자", "은행", "병원", "대학교", "중공업", "건설", "제약", "통신", "증권", "물산",
                "출판사", "학원", "카드", "생명", "식품"]
# brand-like whole names without a generic suffix (what a naive generator might produce)
ORG_WHOLE = ["카로나", "델핀", "오르빗", "제니엄", "모아랩", "트리온", "바르셀", "노빅", "에이론", "루멘"]

# MEWZ-style autobiography templates (format only, no real prompt content)
PERSON_TEMPLATES = [
    "[20대 초반], [대학 도서관]에서, {A:topic} 시험 공부를 하다가 {B:obj} 처음 만난 장면",
    "[30대 중반], [회사 회의실]에서, {A:subj} {B:with} 함께 발표를 준비하는 장면",
    "[고등학교 2학년], [운동장]에서, {A:subj} 친구 {B:obj} 응원하는 장면",
    "{A:voc}, 오늘 {B:topic} 왜 안 왔어? 라고 묻는 장면을 만화 스타일로",
    "[어린 시절], [시골 마당]에서, 할머니가 {A:dir} 부르시는 장면",
    "{A:topic} 내 동생{B:copula}. 둘이 [바닷가]에서 노는 장면",
    "[40대], [병원 복도]에서, {A:subj} {B:with_colloq} 이야기하는 장면",
    "[결혼식장]에서, 신랑 {A:topic} 신부 {B:obj} 바라보며 웃는 장면",
    "{A:or} {B:topic} 상관없이 [교실]에서 함께 사진 찍는 장면",
    "주인공은 {A:copula_polite}. [카페]에서 {B:subj} 기다리는 장면",
]
ORG_TEMPLATES = [
    "[30대 초반], {O:topic} 내 첫 직장이었다. 입사 첫날 장면",
    "[20대 후반], {O:dir} 이직한 날 [사무실] 창밖을 보는 장면",
    "{O:subj} 주최한 [행사장]에서 발표하는 장면",
    "{O:obj} 그만두고 [제주도]로 떠나는 장면",
    "{O:with} 계약을 맺던 [회의실] 장면",
    "내가 다닌 곳은 {O:copula_polite}. [로비]에서 찍은 사진 느낌으로",
]

SLOT = re.compile(r"\{(\w):(\w+)\}")


def render(template: str, ents: dict) -> str:
    return SLOT.sub(lambda m: ents[m.group(1)] + choose(m.group(2), ents[m.group(1)]), template)


def render_with_particles_of(template: str, ents: dict, particle_source: dict) -> str:
    """Write ents but with particles chosen for particle_source (= what naive swap produces)."""
    return SLOT.sub(lambda m: ents[m.group(1)] + choose(m.group(2), particle_source[m.group(1)]),
                    template)


def rand_name(rng, cls=None):
    while True:
        n = rng.choice(SURNAMES) + rng.choice(GIVEN)
        if cls is None or batchim_class(n) == cls:
            return n


def person_trial(rng, strategy):
    tpl = rng.choice(PERSON_TEMPLATES)
    orig = {"A": rand_name(rng), "B": rand_name(rng)}
    while orig["B"] == orig["A"]:
        orig["B"] = rand_name(rng)
    if strategy == "S2":
        sur = {k: rand_name(rng, batchim_class(v)) for k, v in orig.items()}
    else:
        sur = {k: rand_name(rng) for k in orig}
    while sur["B"] == sur["A"] or set(sur.values()) & set(orig.values()):
        sur = {k: rand_name(rng, batchim_class(v) if strategy == "S2" else None) for k, v in orig.items()}
    return tpl, orig, sur


def org_trial(rng, strategy):
    tpl = rng.choice(ORG_TEMPLATES)
    head, suffix = rng.choice(ORG_HEADS), rng.choice(ORG_SUFFIXES)
    orig = {"O": head + suffix}
    if strategy == "S3":
        new_head = rng.choice([h for h in ORG_HEADS if h != head])
        sur = {"O": new_head + suffix}
    elif strategy == "S2":
        cands = [w for w in ORG_WHOLE if batchim_class(w) == batchim_class(orig["O"])]
        sur = {"O": rng.choice(cands) if cands else rng.choice(ORG_WHOLE)}
    else:
        sur = {"O": rng.choice(ORG_WHOLE)}
    return tpl, orig, sur


def run(kind, strategy, rng):
    send_err = restore_err = 0
    for _ in range(N):
        tpl, orig, sur = (person_trial if kind == "person" else org_trial)(rng, strategy)
        o2s = {orig[k]: sur[k] for k in orig}
        s2o = {sur[k]: orig[k] for k in orig}
        fn = replace_with_correction if strategy == "S1" else replace_naive

        original_prompt = render(tpl, orig)
        sent = fn(original_prompt, o2s)
        if sent != render(tpl, sur):
            send_err += 1

        # the external LLM writes fluent Korean around the surrogate it was given
        llm_reply = render(tpl, sur)
        restored = fn(llm_reply, s2o)
        if restored != render(tpl, orig):
            restore_err += 1
    return send_err / N, restore_err / N


REPLY_SHORT_TEMPLATES = [
    "{a:subj} {b:with} 함께 있는 장면을 그렸어요.",
    "{a} 씨{x:topic} 웃고 있고, {b:topic} 옆에 서 있어요.",
    "{a:voc}, 하고 부르는 느낌을 살렸어요.",
    "{a:obj} 중심에 두고 {b:subj} 뒤에 있도록 구성했어요.",
]


def stress_short_name(rng, strategy, alias):
    """LLM reply mentions surrogates by given name only (e.g. '지아 씨'). Measure restore failures.

    alias=False: vault holds only full names; alias=True: vault also maps given name -> given name.
    Failure = output differs from the reference written with the original given names.
    """
    fails = leaks = 0
    for _ in range(N):
        _, orig, sur = person_trial(rng, strategy)
        og = {k: v[1:] for k, v in orig.items()}  # given names
        sg = {k: v[1:] for k, v in sur.items()}
        tpl = rng.choice(REPLY_SHORT_TEMPLATES)
        fill = lambda names: SLOT.sub(  # noqa: E731
            lambda m: names[m.group(1).upper()] + choose(m.group(2), names[m.group(1).upper()])
            if m.group(1) != "x" else choose(m.group(2), "씨"), tpl).replace("{a}", names["A"])
        reply, ref = fill(sg), fill(og)
        mapping = {sur[k]: orig[k] for k in orig}
        if alias:
            mapping.update({sg[k]: og[k] for k in orig})
        fn = replace_with_correction if strategy == "S1" else replace_naive
        restored = fn(reply, mapping)
        if restored != ref:
            fails += 1
        if any(sg[k] != og[k] and sg[k] not in og.values() and sg[k] in restored for k in sg):
            leaks += 1
    return fails / N, leaks / N


def class_entropy(words):
    c = Counter(batchim_class(w) for w in words)
    total = sum(c.values())
    probs = {k: v / total for k, v in c.items()}
    h = -sum(p * math.log2(p) for p in probs.values())
    return probs, h


def main():
    rng = random.Random(SEED)
    rows = []
    for kind, strategies in (("person", ["S0", "S1", "S2"]), ("org", ["S0", "S1", "S2", "S3"])):
        for s in strategies:
            se, re_ = run(kind, s, rng)
            rows.append((kind, s, se, re_))

    names = [s + g for s in SURNAMES for g in GIVEN]
    probs, h = class_entropy(names)

    out = ["| 대상 | 전략 | 보낼 때 조사 오류율 | 복원 때 조사 오류율 |", "|---|---|---|---|"]
    for kind, s, se, re_ in rows:
        out.append(f"| {kind} | {s} | {se:.1%} | {re_:.1%} |")
    print("\n".join(out))
    print()
    print("이름 풀의 받침 클래스 분포:", {k: f"{v:.1%}" for k, v in probs.items()})
    print(f"S2가 노출하는 정보량(받침 클래스 엔트로피): {h:.2f} bits / 이름")
    print(f"(참고) 이름 풀 크기 {len(names)} → 전체 엔트로피 {math.log2(len(names)):.2f} bits")
    print(f"N={N} per cell, seed={SEED}, josa slots={len(JOSA_PAIRS)}")
    print()
    print("[스트레스] LLM 응답이 이름만 줄여 씀 ('지아 씨' 등)")
    print("| 전략 | Vault | 복원 실패율 | 가명이 최종 답에 남은 비율 |")
    print("|---|---|---|---|")
    for s in ("S0", "S1", "S2"):
        for alias in (False, True):
            f, lk = stress_short_name(rng, s, alias)
            print(f"| {s} | {'전체 이름+이름만(별칭)' if alias else '전체 이름만'} | {f:.1%} | {lk:.1%} |")


if __name__ == "__main__":
    main()
