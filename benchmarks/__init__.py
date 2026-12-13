"""100% synthetic Korean PII benchmark pools and prompt templates."""

from .synthetic_korean import (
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
    build_org_pool,
    build_person_pool,
)

__all__ = [
    "GIVEN_NAMES",
    "N_TRIALS",
    "ORG_HEADS",
    "ORG_SUFFIXES",
    "ORG_TEMPLATES",
    "ORG_WHOLE",
    "PERSON_TEMPLATES",
    "REPLY_SHORT_TEMPLATES",
    "SEED",
    "SURNAMES",
    "build_org_pool",
    "build_person_pool",
]
