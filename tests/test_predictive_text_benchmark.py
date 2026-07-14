from __future__ import annotations

from dataclasses import fields, replace
import math
import unittest

import torch

from minimal_quotient_discovery_test import TerminalTransformer
from predictive_text_benchmark import (
    BenchmarkConfig,
    EVENT_TO_ID,
    EVENT_VOCABULARY,
    HELD_OUT_COMPOSITION,
    INTERVENTION_TOKENS,
    OBSERVATION_TOKENS,
    RECURRENT_PAD_ID,
    TERMINAL_PAD_ID,
    TERMINAL_QUERY_ID,
    TextPredictionExample,
    contains_composition,
    evaluate_predictions,
    exact_target_distribution,
    generate_benchmark,
    ngram_diagnostic,
    pack_recurrent,
    pack_terminal_transformer,
    validate_terminal_transformer,
)


TEST_CONFIG = BenchmarkConfig(
    seed=731,
    train_size=320,
    validation_size=48,
    long_test_size=48,
    composition_test_size=96,
    train_context_range=(3, 7),
    validation_context_range=(8, 10),
    long_test_context_range=(24, 28),
    composition_test_context_range=(3, 7),
)


class PredictiveTextBenchmarkTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.dataset = generate_benchmark(TEST_CONFIG)

    def test_generation_is_deterministic_and_split_independent(self) -> None:
        first = generate_benchmark(TEST_CONFIG)
        second = generate_benchmark(TEST_CONFIG)
        self.assertEqual(first, second)

        resized = generate_benchmark(replace(TEST_CONFIG, composition_test_size=97))
        self.assertEqual(first.train, resized.train)
        self.assertEqual(first.validation, resized.validation)
        self.assertEqual(first.test_long, resized.test_long)
        self.assertEqual(first.test_composition, resized.test_composition[:96])

        changed_seed = generate_benchmark(replace(TEST_CONFIG, seed=732))
        self.assertNotEqual(first.train, changed_seed.train)

    def test_no_hidden_state_or_target_leaks_into_model_inputs(self) -> None:
        example = self.dataset.train[0]
        public_fields = {field.name for field in fields(TextPredictionExample)}
        public_keys = set(example.to_record())
        self.assertFalse(any("hidden" in name or "state" in name for name in public_fields))
        self.assertFalse(any("hidden" in name or "state" in name for name in public_keys))
        self.assertTrue(set(example.input_tokens) <= set(EVENT_VOCABULARY))
        self.assertEqual(exact_target_distribution(example.input_tokens), example.oracle_probabilities)

        flipped_target = OBSERVATION_TOKENS[1 - example.target_index]
        altered = replace(example, target_token=flipped_target)
        recurrent_original = pack_recurrent([example])
        recurrent_altered = pack_recurrent([altered])
        terminal_original = pack_terminal_transformer([example])
        terminal_altered = pack_terminal_transformer([altered])

        self.assertTrue(torch.equal(recurrent_original.tokens, recurrent_altered.tokens))
        self.assertTrue(torch.equal(recurrent_original.lengths, recurrent_altered.lengths))
        self.assertTrue(torch.equal(terminal_original.tokens, terminal_altered.tokens))
        self.assertTrue(
            torch.equal(
                terminal_original.query_positions,
                terminal_altered.query_positions,
            )
        )
        self.assertNotEqual(recurrent_original.labels.item(), recurrent_altered.labels.item())
        self.assertNotEqual(terminal_original.labels.item(), terminal_altered.labels.item())

        train_inputs = {example.input_tokens for example in self.dataset.train}
        evaluation_inputs = {
            example.input_tokens
            for example in (
                self.dataset.validation
                + self.dataset.test_long
                + self.dataset.test_composition
            )
        }
        self.assertTrue(train_inputs.isdisjoint(evaluation_inputs))

    def test_composition_and_length_generalization_are_held_out(self) -> None:
        self.assertTrue(
            all(
                not contains_composition(example.intervention_tokens, HELD_OUT_COMPOSITION)
                for example in self.dataset.train
            )
        )
        self.assertTrue(
            all(
                contains_composition(example.intervention_tokens, HELD_OUT_COMPOSITION)
                for example in self.dataset.test_composition
            )
        )
        seen_train_interventions = {
            token
            for example in self.dataset.train
            for token in example.intervention_tokens
        }
        self.assertEqual(seen_train_interventions, set(INTERVENTION_TOKENS))
        self.assertLessEqual(
            max(example.context_steps for example in self.dataset.test_composition),
            max(example.context_steps for example in self.dataset.train),
        )
        self.assertGreaterEqual(
            min(example.context_steps for example in self.dataset.test_long),
            3 * max(example.context_steps for example in self.dataset.train),
        )

    def test_equal_local_suffixes_have_different_exact_targets(self) -> None:
        diagnostic = ngram_diagnostic(self.dataset.train, order=4)
        self.assertGreater(diagnostic.collision_groups, 0)
        self.assertGreater(diagnostic.ambiguous_groups, 0)
        self.assertGreater(float(diagnostic.max_probability_gap), 0.05)
        self.assertGreater(diagnostic.excess_negative_log_likelihood, 0.0)

    def test_exact_metrics_are_zero_regret_for_oracle_probabilities(self) -> None:
        examples = self.dataset.validation
        oracle = [
            [float(probability) for probability in example.oracle_probabilities]
            for example in examples
        ]
        metrics = evaluate_predictions(examples, oracle, from_logits=False)
        self.assertEqual(metrics.count, len(examples))
        self.assertAlmostEqual(metrics.oracle_brier, 0.0, places=15)
        self.assertAlmostEqual(metrics.oracle_kl, 0.0, places=14)
        self.assertAlmostEqual(
            metrics.oracle_cross_entropy,
            metrics.oracle_entropy,
            places=14,
        )
        self.assertTrue(math.isfinite(metrics.sampled_negative_log_likelihood))

    def test_cpu_adapters_match_recurrent_and_terminal_contracts(self) -> None:
        examples = self.dataset.train[:5]
        recurrent = pack_recurrent(examples)
        self.assertEqual(recurrent.tokens.device.type, "cpu")
        self.assertEqual(tuple(recurrent.tokens.shape), (5, max(map(len, (ex.input_tokens for ex in examples)))))
        self.assertTrue((recurrent.tokens <= RECURRENT_PAD_ID).all())
        for row, example in enumerate(examples):
            length = recurrent.lengths[row].item()
            expected = torch.tensor([EVENT_TO_ID[token] for token in example.input_tokens])
            self.assertTrue(torch.equal(recurrent.tokens[row, :length], expected))

        terminal = pack_terminal_transformer(examples)
        self.assertEqual(terminal.tokens.device.type, "cpu")
        self.assertTrue(
            set(terminal.tokens.unique().tolist()) <= {0, 1, TERMINAL_QUERY_ID, TERMINAL_PAD_ID}
        )
        for row, query_position in enumerate(terminal.query_positions.tolist()):
            self.assertEqual(terminal.tokens[row, query_position].item(), TERMINAL_QUERY_ID)
            self.assertFalse(terminal.padding_mask[row, query_position].item())

        model = TerminalTransformer(width=8, layers=1).cpu().eval()
        validate_terminal_transformer(model)
        with torch.no_grad():
            logits = model(*terminal.model_args)
        self.assertEqual(tuple(logits.shape), (len(examples), len(OBSERVATION_TOKENS)))
        self.assertEqual(logits.device.type, "cpu")


if __name__ == "__main__":
    unittest.main()
