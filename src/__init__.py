"""Morphology-aware reversible pseudonymization gateway for Korean LLM prompts."""

from .josa import CodaClass, JOSA_PAIRS, batchim_class, choose_josa, jongseong
from .gateway import (
    AliasVault,
    PseudonymizationGateway,
    Strategy,
    replace_naive,
    single_pass_scan,
)

__all__ = [
    "AliasVault",
    "CodaClass",
    "JOSA_PAIRS",
    "PseudonymizationGateway",
    "Strategy",
    "batchim_class",
    "choose_josa",
    "jongseong",
    "replace_naive",
    "single_pass_scan",
]
