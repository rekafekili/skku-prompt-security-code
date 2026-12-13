# Reversible Pseudonymization for Korean Prompts: Particle Agreement and Alias-Resilient Restoration

**ADS5035: Data-Driven Security and Privacy — Final Project Code Package**  
**Team PT11** | Seongyun Cho, Sodam Jeong · Sungkyunkwan University (SKKU)

Official implementation and 100% synthetic Korean prompt benchmark for **"Reversible Pseudonymization for Korean Prompts: Particle Agreement and Alias-Resilient Restoration"** (`FinalPaper_PT11.pdf` / `Poster_PT11.pdf`).

---

## Quick Start (One-Command Paper Reproduction)

Requires **Python 3.9+** (standard library only; zero external dependencies).

```bash
python3 experiments/reproduce_paper.py
```

This single command deterministically reproduces (`seed = 20261121`, `N = 3,000` trials per cell across 10 Korean allomorphic particle slots):
1. **Propositions 1 & 2 (Section 4.2)**: Closed-form single-entity ($p_1 = 46.5\%$) and two-entity ($p_2 = 71.3\%$) particle mismatch expectations, pool entropy ($H(X) = 9.97\text{ bits}$), and coda-class mutual-information leakage ($0.00\text{ bits}$ for **S1** vs. $1.46\text{ bits}$ for **S2**, retaining $85.4\%$ residual uncertainty).
2. **Table 4 (RQ1 — Bidirectional Particle Mismatch & Latency)**: Naive direct span replacement (**S0**: `68.5%` person, `33.1%` organization errors) vs. **S1 / S2 / S3** (`0.0%` outbound & inbound errors at `~0.03 ms` per prompt).
3. **Table 5 (RQ3 — Surname-Truncation Restoration Stress Test)**: Orthogonal error decomposition into Surrogate Leak Rate (`SLR`), Entity Mismatch / Homonym Collision Rate (`EMR`), and Restored Particle Error (`PER_out`), showing `99.0% -> 0.0%` leak elimination via the **Full + Given-Name Alias Vault** and `2.0% -> 0.0%` collision elimination via **Distinct Given-Name Session Sampling** (Algorithm 1).

---

## Repository Structure

```text
skku-prompt-security-code/
├── src/
│   ├── josa.py                 # O(1) Unicode Hangul syllable coda arithmetic & 10-slot particle selector
│   └── gateway.py              # Bidirectional gateway (S0-S4), AliasVault, distinct sampling & single-pass scanner
├── benchmarks/
│   └── synthetic_korean.py     # 100% synthetic Korean person (M=1,000) & org (300) pools + templates
├── experiments/
│   ├── reproduce_paper.py      # Full reproduction suite for Propositions 1-2 & Tables 3-5
│   └── pilot_josa/             # Round 2 milestone pilot scripts & archived results
└── paper/
    ├── main.tex                # NeurIPS 2026 workshop paper LaTeX manuscript
    ├── references.bib          # Verified BibTeX bibliography
    └── neurips_2026.sty        # Official NeurIPS 2026 style file
```

---

## Data Privacy & Governance

- **100% Synthetic Data**: Zero real user or student prompt texts are included anywhere in this repository. All names, compound organizations, and templates in `benchmarks/synthetic_korean.py` are purely synthetic.
- Sensitive local environment files (`.env`) and participant records are strictly excluded via `.gitignore`.
