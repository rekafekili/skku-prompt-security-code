"""Bidirectional Korean pseudonymization gateway and collision-free Alias Vault.

Implements Section 4.2-4.3 (Strategies S0-S4 and Algorithm 1) of:
  "Reversible Pseudonymization for Korean Prompts:
   Particle Agreement and Alias-Resilient Restoration" (Team PT11, SKKU).
"""

from dataclasses import dataclass, field
import random
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Set, Tuple

from .josa import batchim_class, choose_josa, match_josa

Strategy = Literal["S0", "S1", "S2", "S3", "S4"]
EntityType = Literal["PER", "ORG_AFF", "ORG_TOPIC"]


def single_pass_scan(
    text: str,
    mapping: Dict[str, str],
    fix_josa: bool = True,
) -> str:
    """Single-pass longest-prefix scanner with optional O(1) adjacent particle re-selection.

    Scanning in a single left-to-right pass prevents cascading double-replacement bugs
    when a restored given name coincides with another surrogate key in the session vault.
    """
    if not mapping:
        return text
    keys = sorted(mapping.keys(), key=len, reverse=True)
    out: List[str] = []
    i = 0
    n = len(text)
    while i < n:
        matched = False
        for key in keys:
            if text.startswith(key, i):
                replacement = mapping[key]
                out.append(replacement)
                i += len(key)
                if fix_josa:
                    josa_hit = match_josa(text, i)
                    if josa_hit is not None:
                        surface_form, slot = josa_hit
                        out.append(choose_josa(slot, replacement))
                        i += len(surface_form)
                matched = True
                break
        if not matched:
            out.append(text[i])
            i += 1
    return "".join(out)


def replace_naive(text: str, mapping: Dict[str, str]) -> str:
    """Baseline sequential string replacement (S0 / naive English-centric proxy behavior)."""
    for key in sorted(mapping.keys(), key=len, reverse=True):
        text = text.replace(key, mapping[key])
    return text


@dataclass
class AliasVault:
    """Session-scoped bidirectional lookup vault supporting full names and given-name aliases."""

    forward_map: Dict[str, str] = field(default_factory=dict)
    reverse_map: Dict[str, str] = field(default_factory=dict)
    used_given_names: Set[str] = field(default_factory=set)

    def register_person(
        self,
        original_full: str,
        surrogate_full: str,
        include_given_alias: bool = True,
    ) -> None:
        """Register full-name mapping and (optionally) surname-dropped given-name alias."""
        self.forward_map[original_full] = surrogate_full
        self.reverse_map[surrogate_full] = original_full
        if len(original_full) >= 2:
            self.used_given_names.add(original_full[1:])
        if len(surrogate_full) >= 2:
            self.used_given_names.add(surrogate_full[1:])
        if include_given_alias and len(original_full) >= 2 and len(surrogate_full) >= 2:
            self.reverse_map[surrogate_full[1:]] = original_full[1:]

    def register_org(self, original_org: str, surrogate_org: str) -> None:
        """Register affiliated organization mapping."""
        self.forward_map[original_org] = surrogate_org
        self.reverse_map[surrogate_org] = original_org


class PseudonymizationGateway:
    """Morphology-aware bidirectional pseudonymization gateway (Algorithm 1)."""

    def __init__(
        self,
        person_pool: Sequence[str],
        org_heads: Sequence[str],
        org_whole_pool: Sequence[str],
        strategy: Strategy = "S1",
        enable_alias_vault: bool = True,
        distinct_given_names: bool = True,
    ) -> None:
        self.person_pool: List[str] = list(person_pool)
        self.org_heads: List[str] = list(org_heads)
        self.org_whole_pool: List[str] = list(org_whole_pool)
        self.strategy: Strategy = strategy
        self.enable_alias_vault: bool = enable_alias_vault
        self.distinct_given_names: bool = distinct_given_names

    def pseudonymize(
        self,
        prompt: str,
        entities: Iterable[Tuple[str, EntityType, Optional[Tuple[str, str]]]],
        rng: random.Random,
    ) -> Tuple[str, AliasVault]:
        """Pseudonymize detected entities in `prompt` and return (sanitized_prompt, vault).

        Args:
            prompt: Raw Korean user prompt.
            entities: Iterable of (surface_span, entity_type, optional_(org_head, org_suffix)).
            rng: Seeded random number generator for reproducible surrogate sampling.
        """
        entity_list = list(entities)
        all_originals = {span for span, _, _ in entity_list}
        vault = AliasVault(
            used_given_names={
                span[1:] for span, etype, _ in entity_list if etype == "PER" and len(span) >= 2
            }
        )

        per_idx = 0
        org_idx = 0
        for span, etype, org_parts in entity_list:
            if etype == "ORG_TOPIC" or span in vault.forward_map:
                # Public topic entities follow the KEEP policy (Section 3.1).
                continue

            if etype == "PER":
                per_idx += 1
                if self.strategy == "S4":
                    surrogate = f"[이름{per_idx}]"
                    vault.register_person(span, surrogate, include_given_alias=False)
                else:
                    target_cls = batchim_class(span) if self.strategy == "S2" else None
                    candidates = [
                        cand
                        for cand in self.person_pool
                        if cand not in all_originals
                        and cand not in vault.reverse_map
                        and (target_cls is None or batchim_class(cand) == target_cls)
                        and (not self.distinct_given_names or cand[1:] not in vault.used_given_names)
                    ]
                    surrogate = rng.choice(candidates)
                    vault.register_person(
                        span,
                        surrogate,
                        include_given_alias=self.enable_alias_vault,
                    )

            elif etype == "ORG_AFF":
                org_idx += 1
                if self.strategy == "S4":
                    surrogate = f"[기관{org_idx}]"
                elif self.strategy == "S3" and org_parts is not None:
                    head, suffix = org_parts
                    alt_heads = [h for h in self.org_heads if h != head]
                    surrogate = rng.choice(alt_heads) + suffix
                elif self.strategy == "S2":
                    target_cls = batchim_class(span)
                    cands = [w for w in self.org_whole_pool if batchim_class(w) == target_cls]
                    surrogate = rng.choice(cands if cands else self.org_whole_pool)
                else:
                    surrogate = rng.choice(self.org_whole_pool)
                vault.register_org(span, surrogate)

        fix_josa = self.strategy == "S1"
        if self.strategy == "S0":
            sanitized = replace_naive(prompt, vault.forward_map)
        else:
            sanitized = single_pass_scan(prompt, vault.forward_map, fix_josa=fix_josa)
        return sanitized, vault

    def restore(self, llm_reply: str, vault: AliasVault) -> str:
        """Restore surrogates (and truncated given-name aliases) in `llm_reply`."""
        if self.strategy == "S0":
            return replace_naive(llm_reply, vault.reverse_map)
        return single_pass_scan(
            llm_reply,
            vault.reverse_map,
            fix_josa=(self.strategy == "S1"),
        )
