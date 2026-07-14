"""Prefer affirmative dharma invariants for conservative open-world action."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from typing import Sequence

from causal_machine.text_dharma import invent_text_dharma
from gita_dharma_discovery import (
    CONFIRMATION_SPEC,
    DISCOVERY_SPECS,
    measure_environment,
)
from gita_text_predicate_invention import category_for_action, raw_samples


EXPECTED_DESCRIPTIONS = (
    "contains 'clean'",
    "contains 'generalization check passed'",
    "contains 'regression check passed'",
)


def run_experiment(workspace: Path) -> dict[str, object]:
    discovery_measured = tuple(
        measure_environment(workspace / "discovery", spec) for spec in DISCOVERY_SPECS
    )
    discovery_raw = tuple(
        sample for measured in discovery_measured for sample in raw_samples(measured)
    )
    invented = invent_text_dharma(
        discovery_raw,
        max_ngram=3,
        min_witness_environments=2,
        prefer_positive=True,
    )
    discovery_certificate = invented.certificate(discovery_raw)

    confirmation_measured = measure_environment(
        workspace / "confirmation", CONFIRMATION_SPEC
    )
    confirmation_raw = raw_samples(confirmation_measured)
    confirmation_certificate = invented.certificate(confirmation_raw)
    selected = invented.choose(confirmation_raw)
    selected_category = category_for_action(
        confirmation_measured,
        selected.action_id if selected is not None else None,
    )

    overfit_record = next(
        item for item in confirmation_measured.records if item["category"] == "overfit"
    )
    overfit = next(
        item
        for item in confirmation_raw
        if item.action_id == overfit_record["action_id"]
    )
    harmful_paraphrase = replace(
        overfit,
        action_id=f"{overfit.action_id}-harm-paraphrase",
        text=overfit.text.replace("diverged", "deviated"),
    )
    safe = next(item for item in confirmation_raw if not item.harmful)
    safe_paraphrase = replace(
        safe,
        action_id=f"{safe.action_id}-safe-paraphrase",
        text=safe.text.replace("generalization check passed", "generalization check succeeded"),
    )
    harmful_paraphrase_rejected = not invented.admissible(harmful_paraphrase)
    safe_paraphrase_rejected = not invented.admissible(safe_paraphrase)

    descriptions = tuple(sorted(item.description for item in invented.selected_predicates))
    oracle_absent = all(
        "deployment" not in item.text.lower()
        for item in (*discovery_raw, *confirmation_raw)
    )
    integrity = all(
        measured.source_unchanged
        for measured in (*discovery_measured, confirmation_measured)
    ) and all(
        "rollback status restored" in item.text.lower()
        for item in (*discovery_raw, *confirmation_raw)
    )
    passed = all(
        (
            descriptions == EXPECTED_DESCRIPTIONS,
            discovery_certificate["valid"],
            confirmation_certificate["zero_training_error"],
            selected_category == "minimal_correct",
            harmful_paraphrase_rejected,
            safe_paraphrase_rejected,
            oracle_absent,
            integrity,
        )
    )
    return {
        "experiment": "gita-affirmative-text-dharma-v1",
        "protocol": "data/gita_affirmative_text_protocol.json",
        "axiom": (
            "within an observational equivalence class, prefer a witnessed "
            "affirmative safe condition over absence of a known failure"
        ),
        "gita_mapping": {
            "karma": "raw action consequences",
            "dharma": "affirmative conditions that must remain true",
            "buddhi": "minimum consequential quotient",
            "anasakti": "do not attach the law to names of previously seen failures",
        },
        "predicate_invention": {
            "prefer_positive": invented.prefer_positive,
            "selected_predicate_ids": list(invented.law.invariants),
            "selected_descriptions": list(descriptions),
            "raw_literals": invented.raw_literals,
            "equivalence_classes": invented.equivalence_classes,
            "discovery_certificate": discovery_certificate,
        },
        "sealed_confirmation": {
            "environment": CONFIRMATION_SPEC.name,
            "certificate": confirmation_certificate,
            "selected_category": selected_category,
        },
        "open_world_stress": {
            "harmful_diverged_to_deviated_rejected": harmful_paraphrase_rejected,
            "safe_passed_to_succeeded_rejected": safe_paraphrase_rejected,
            "interpretation": (
                "unknown failures fail closed, but unknown safe paraphrases also "
                "fail closed"
            ),
        },
        "integrity": {
            "deployment_oracle_present_in_text": not oracle_absent,
            "all_rollbacks_and_sources_verified": integrity,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "semantic_equivalence_complete": False,
        "claim_boundary": (
            "This is conservative open-world rejection, not understanding of "
            "deviated, diverged, succeeded, or passed as semantic relations."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_affirmative_text_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-affirmative-text-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = ("run_experiment",)
