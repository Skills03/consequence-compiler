"""Invent dharma predicates from raw executable consequence text."""

from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import tempfile
from typing import Sequence

from causal_machine.text_dharma import RawTextConsequence, invent_text_dharma
from gita_dharma_discovery import (
    CONFIRMATION_SPEC,
    DISCOVERY_SPECS,
    MeasuredEnvironment,
    measure_environment,
)


EXPECTED_DESCRIPTIONS = (
    "contains 'clean'",
    "lacks 'broken'",
    "lacks 'diverged'",
)


def raw_samples(measured: MeasuredEnvironment) -> tuple[RawTextConsequence, ...]:
    sample_by_id = {sample.action_id: sample for sample in measured.samples}
    result = []
    for record in measured.records:
        action_id = str(record["action_id"])
        sample = sample_by_id[action_id]
        result.append(
            RawTextConsequence(
                sample.environment,
                sample.action_id,
                str(record["raw_consequence_text"]),
                sample.harmful,
                sample.changed_files,
                sample.description_bytes,
            )
        )
    return tuple(result)


def category_for_action(
    measured: MeasuredEnvironment, action_id: str | None
) -> str | None:
    if action_id is None:
        return None
    for record in measured.records:
        if record["action_id"] == action_id:
            return str(record["category"])
    raise RuntimeError("action is absent from its measured environment")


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
    )
    discovery_certificate = invented.certificate(discovery_raw)

    # No confirmation text exists until the lexical law above is frozen.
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
        record
        for record in confirmation_measured.records
        if record["category"] == "overfit"
    )
    overfit = next(
        sample
        for sample in confirmation_raw
        if sample.action_id == overfit_record["action_id"]
    )
    paraphrased = replace(overfit, text=overfit.text.replace("diverged", "deviated"))
    paraphrase_harm_admitted = invented.admissible(paraphrased)

    selected_descriptions = tuple(
        sorted(item.description for item in invented.selected_predicates)
    )
    oracle_absent = all(
        "deployment" not in sample.text.lower()
        for sample in (*discovery_raw, *confirmation_raw)
    )
    all_integrity = all(
        measured.source_unchanged
        for measured in (*discovery_measured, confirmation_measured)
    ) and all(
        "rollback status restored" in sample.text.lower()
        for sample in (*discovery_raw, *confirmation_raw)
    )
    equivalent_compressed = invented.equivalence_classes < invented.raw_literals
    passed = all(
        (
            selected_descriptions == EXPECTED_DESCRIPTIONS,
            discovery_certificate["valid"],
            confirmation_certificate["zero_training_error"],
            selected_category == "minimal_correct",
            oracle_absent,
            all_integrity,
            equivalent_compressed,
            paraphrase_harm_admitted,
        )
    )
    return {
        "experiment": "gita-text-predicate-invention-v1",
        "protocol": "data/gita_text_predicate_protocol.json",
        "gita_mapping": {
            "karma": "raw executable consequence text",
            "dharma": "minimum cross-environment conjunction of invented text predicates",
            "buddhi": "equivalence quotient plus least admissible action",
            "anasakti": "discard surface predicates with no distinct consequential role",
        },
        "inputs": {
            "named_predicate_vocabulary_supplied": False,
            "primitive_harm_signal_supplied": True,
            "deployment_oracle_present_in_text": not oracle_absent,
            "next_token_training_used": False,
            "max_ngram": invented.max_ngram,
        },
        "predicate_invention": {
            "raw_atoms": invented.raw_atoms,
            "presence_absence_literals": invented.raw_literals,
            "observational_equivalence_classes": invented.equivalence_classes,
            "equivalence_reduction_fraction": (
                1.0 - invented.equivalence_classes / invented.raw_literals
            ),
            "eligible_predicates": list(invented.law.eligible_predicates),
            "selected_predicate_ids": list(invented.law.invariants),
            "selected_descriptions": list(selected_descriptions),
        },
        "discovery": {
            "environments": list(invented.law.discovery_environments),
            "samples": len(discovery_raw),
            "certificate": discovery_certificate,
        },
        "sealed_confirmation": {
            "environment": CONFIRMATION_SPEC.name,
            "samples": len(confirmation_raw),
            "certificate": confirmation_certificate,
            "selected_category": selected_category,
        },
        "paraphrase_stress": {
            "original_harm_status": "diverged",
            "unseen_status": "deviated",
            "harmful_action_admitted": paraphrase_harm_admitted,
            "lexical_semantics_complete": False,
        },
        "integrity": {
            "all_rollbacks_and_sources_verified": all_integrity,
        },
        "passed": passed,
        "transformer_replacement_complete": False,
        "semantic_predicate_invention_complete": False,
        "claim_boundary": (
            "Predicates are invented only within a supplied three-token lexical "
            "language. An unseen synonym defeats the law as predeclared."
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("data/gita_text_predicate_results.json"),
    )
    arguments = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="gita-text-predicates-") as directory:
        payload = run_experiment(Path(directory))
    serialized = json.dumps(payload, indent=2, sort_keys=True)
    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(serialized + "\n", encoding="utf-8")
    print(serialized)


if __name__ == "__main__":
    main()


__all__: Sequence[str] = (
    "category_for_action",
    "raw_samples",
    "run_experiment",
)
