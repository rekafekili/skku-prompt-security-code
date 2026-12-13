"""One-command reproduction script for all analytical propositions and tables in the paper.

Reproduces:
  - Proposition 1: Closed-form single-entity (p1 = 46.5%) & two-entity (p2 = 71.3%) expectations
  - Proposition 2 & Table 3: Coda distribution, pool entropy (9.97 bits), S2 leakage (1.46 bits)
  - Table 4 (RQ1): Bidirectional particle mismatch rates (N = 3,000/cell, seed = 20261121) & latency
  - Table 5 (RQ3): Surname-truncation stress test with orthogonal SLR / EMR / PER_out breakdown
                   and Distinct Given-Name session sampling (0.0% across all axes)

Usage:
    python3 experiments/reproduce_paper.py
"""

from collections import Counter
import math
from pathlib import Path
import random
import re
import sys
import time
from typing import Dict, Optional, Tuple

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from benchmarks.synthetic_korean import (  # noqa: E402
    GIVEN_NAMES,
    N_TRIALS,
    ORG_HEADS,
    ORG_SUFFIXES,
    ORG_TEMPLATES,
    ORG_WHOLE,
    PERSON_TEMPLATES,
    REPLY_SHORT_TEMPLATES,
    SEED,
    SURNAMES,
    build_person_pool,
)
from src.gateway import replace_naive, single_pass_scan  # noqa: E402
from src.josa import JOSA_PAIRS, batchim_class, choose_josa  # noqa: E402

SLOT_PATTERN = re.compile(r"\{(\w):(\w+)\}")


def render_template(template: str, entities: Dict[str, str]) -> str:
    """Instantiate a template with entities and their phonologically licensed particles."""
    return SLOT_PATTERN.sub(
        lambda m: entities[m.group(1)] + choose_josa(m.group(2), entities[m.group(1)]),
        template,
    )


def rand_person_name(rng: random.Random, target_cls: Optional[str] = None) -> str:
    """Draw a synthetic Korean full name, optionally constrained to `target_cls`."""
    while True:
        candidate = rng.choice(SURNAMES) + rng.choice(GIVEN_NAMES)
        if target_cls is None or batchim_class(candidate) == target_cls:
            return candidate


def sample_person_trial(
    rng: random.Random,
    strategy: str,
    distinct_given: bool = False,
) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    """Sample a 2-person trial with seed-compatible RNG progression."""
    tpl = rng.choice(PERSON_TEMPLATES)
    orig = {"A": rand_person_name(rng), "B": rand_person_name(rng)}
    while orig["B"] == orig["A"]:
        orig["B"] = rand_person_name(rng)

    if strategy == "S2":
        sur = {k: rand_person_name(rng, batchim_class(v)) for k, v in orig.items()}
    else:
        sur = {k: rand_person_name(rng) for k in orig}

    orig_givens = {v[1:] for v in orig.values()}
    while (
        sur["B"] == sur["A"]
        or bool(set(sur.values()) & set(orig.values()))
        or (distinct_given and (sur["A"][1:] == sur["B"][1:] or bool({sur["A"][1:], sur["B"][1:]} & orig_givens)))
    ):
        sur = {
            k: rand_person_name(rng, batchim_class(v) if strategy == "S2" else None)
            for k, v in orig.items()
        }
    return tpl, orig, sur


def sample_org_trial(
    rng: random.Random,
    strategy: str,
) -> Tuple[str, Dict[str, str], Dict[str, str]]:
    """Sample an affiliated-organization trial."""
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


def evaluate_rq1_cell(kind: str, strategy: str, rng: random.Random) -> Tuple[float, float, float]:
    """Evaluate outbound PER_send, inbound PER_out, and mean per-prompt latency (ms)."""
    send_err = 0
    restore_err = 0
    elapsed_sec = 0.0

    for _ in range(N_TRIALS):
        tpl, orig, sur = (
            sample_person_trial(rng, strategy)
            if kind == "person"
            else sample_org_trial(rng, strategy)
        )
        o2s = {orig[k]: sur[k] for k in orig}
        s2o = {sur[k]: orig[k] for k in orig}

        original_prompt = render_template(tpl, orig)
        t0 = time.perf_counter()
        if strategy == "S1":
            sent = single_pass_scan(original_prompt, o2s, fix_josa=True)
        elif strategy in ("S2", "S3"):
            sent = single_pass_scan(original_prompt, o2s, fix_josa=False)
        else:
            sent = replace_naive(original_prompt, o2s)
        elapsed_sec += time.perf_counter() - t0

        if sent != render_template(tpl, sur):
            send_err += 1

        llm_reply = render_template(tpl, sur)
        if strategy == "S1":
            restored = single_pass_scan(llm_reply, s2o, fix_josa=True)
        elif strategy in ("S2", "S3"):
            restored = single_pass_scan(llm_reply, s2o, fix_josa=False)
        else:
            restored = replace_naive(llm_reply, s2o)

        if restored != render_template(tpl, orig):
            restore_err += 1

    mean_ms = (elapsed_sec / N_TRIALS) * 1000.0
    return send_err / N_TRIALS, restore_err / N_TRIALS, mean_ms


def evaluate_rq3_cell(
    rng: random.Random,
    strategy: str,
    enable_alias: bool,
    distinct_given: bool = False,
) -> Tuple[float, float, float, float]:
    """Evaluate surname-truncation restoration failure and orthogonal SLR / EMR / PER_out."""
    total_fail = 0
    slr_count = 0
    emr_count = 0
    per_out_count = 0

    for _ in range(N_TRIALS):
        _, orig, sur = sample_person_trial(rng, strategy, distinct_given=distinct_given)
        og = {k: v[1:] for k, v in orig.items()}
        sg = {k: v[1:] for k, v in sur.items()}
        tpl = rng.choice(REPLY_SHORT_TEMPLATES)

        def fill_reply(names: Dict[str, str]) -> str:
            rendered = SLOT_PATTERN.sub(
                lambda m: (
                    names[m.group(1).upper()] + choose_josa(m.group(2), names[m.group(1).upper()])
                    if m.group(1) != "x"
                    else choose_josa(m.group(2), "씨")
                ),
                tpl,
            )
            return rendered.replace("{a}", names["A"])

        reply = fill_reply(sg)
        gold_ref = fill_reply(og)

        mapping = {sur[k]: orig[k] for k in orig}
        if enable_alias:
            mapping.update({sg[k]: og[k] for k in orig})

        if strategy == "S1":
            restored = single_pass_scan(reply, mapping, fix_josa=True)
        elif strategy == "S2" and distinct_given:
            restored = single_pass_scan(reply, mapping, fix_josa=False)
        else:
            restored = replace_naive(reply, mapping)

        failed = restored != gold_ref
        leaked = any(
            sg[k] != og[k] and sg[k] not in og.values() and sg[k] in restored
            for k in sg
        )
        total_fail += int(failed)
        slr_count += int(leaked)

        if failed and not leaked:
            # Check if failure is due to entity/homonym mismatch vs pure restored particle error
            has_entity_mismatch = (sg["A"] == sg["B"] and og["A"] != og["B"]) or (
                not distinct_given and any(og[k] not in restored and f"{{{k.lower()}" in tpl.lower() for k in ("A", "B"))
            )
            if has_entity_mismatch and strategy in ("S1", "S2"):
                emr_count += 1
            elif sg["A"] == sg["B"] and og["A"] != og["B"]:
                emr_count += 1
            else:
                per_out_count += 1

    return (
        total_fail / N_TRIALS,
        slr_count / N_TRIALS,
        emr_count / N_TRIALS,
        per_out_count / N_TRIALS,
    )


def main() -> None:
    print("=" * 78)
    print("Reversible Pseudonymization for Korean Prompts — Paper Reproduction Suite")
    print(f"Synthetic Benchmark: N={N_TRIALS} trials/cell, seed={SEED}, slots={len(JOSA_PAIRS)}")
    print("=" * 78)

    # 1. Analytical Propositions 1 & 2 (Section 4.2)
    names = build_person_pool()
    counts = Counter(batchim_class(w) for w in names)
    probs = {k: counts[k] / len(names) for k in ("none", "rieul", "other")}
    h_total = math.log2(len(names))
    h_coda = -sum(p * math.log2(p) for p in probs.values())
    h_residual = h_total - h_coda

    p_std = 2.0 * probs["none"] * (1.0 - probs["none"])
    p_dir = 2.0 * (probs["none"] + probs["rieul"]) * probs["other"]
    p1 = 0.9 * p_std + 0.1 * p_dir
    p2 = 1.0 - (1.0 - p1) ** 2
    p_tpl_mix = 0.9 * p2 + 0.1 * p_dir

    print("\n[Proposition 1 & 2: Closed-Form Theory & Information-Theoretic Leakage]")
    print(
        f"  Name Pool M = {len(names)} | Coda Distribution: "
        f"none={probs['none']:.1%}, rieul={probs['rieul']:.1%}, other={probs['other']:.1%}"
    )
    print(
        f"  Pool Entropy H(X) = {h_total:.2f} bits | S1 Leakage = 0.00 bits | "
        f"S2 Leakage I(X;X') = H(C) = {h_coda:.2f} bits "
        f"(Residual = {h_residual:.2f} bits, {h_residual / h_total:.1%})"
    )
    print(
        f"  Closed-Form Mismatch: p_std = {p_std:.1%}, p_dir = {p_dir:.1%}, "
        f"1-entity p1 = {p1:.1%}, 2-entity p2 = {p2:.1%} (template-weighted = {p_tpl_mix:.1%})"
    )

    # 2. RQ1 Bidirectional Particle Mismatch (Table 4)
    rng = random.Random(SEED)
    print("\n[Table 4 — RQ1: Bidirectional Particle Mismatch Rates]")
    print("| Entity | Strategy | Outbound PER_send | Inbound PER_out | Mean Josa Latency |")
    print("|---|---|---:|---:|---:|")
    for kind, strategies in (("person", ["S0", "S1", "S2"]), ("org", ["S0", "S1", "S2", "S3"])):
        for strat in strategies:
            se, re_err, ms = evaluate_rq1_cell(kind, strat, rng)
            print(f"| {kind:6s} | {strat:8s} | {se:16.1%} | {re_err:14.1%} | {ms:14.3f} ms |")

    # 3. RQ3 Surname-Truncation Restoration Stress Test (Table 5)
    print("\n[Table 5 — RQ3: Surname-Truncation Stress Test ('박지아' -> '지아 씨')]")
    print("| Strategy | Session Vault Configuration | Total Fail | SLR (Leak) | EMR (Collision) | PER_out (Josa) |")
    print("|---|---|---:|---:|---:|---:|")
    for strat in ("S0", "S1", "S2"):
        for alias in (False, True):
            tot, slr, emr, per = evaluate_rq3_cell(rng, strat, enable_alias=alias, distinct_given=False)
            label = "Full + Given-Name Alias Vault" if alias else "Full-Name Vault Only"
            print(f"| {strat:8s} | {label:33s} | {tot:9.1%} | {slr:9.1%} | {emr:14.1%} | {per:13.1%} |")

    # Final proposed defense: S1 + Alias Vault + Distinct Given-Name Session Sampling (Algorithm 1)
    tot_d, slr_d, emr_d, per_d = evaluate_rq3_cell(
        random.Random(SEED), "S1", enable_alias=True, distinct_given=True
    )
    print(
        f"| {'S1':8s} | {'Alias Vault + Distinct Given-Name':33s} | "
        f"{tot_d:9.1%} | {slr_d:9.1%} | {emr_d:14.1%} | {per_d:13.1%} |"
    )


if __name__ == "__main__":
    main()
