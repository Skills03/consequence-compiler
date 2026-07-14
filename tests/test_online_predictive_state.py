import unittest

import numpy as np

from online_predictive_state import OnlinePredictiveState


class _OnePassStream:
    def __init__(self, length: int) -> None:
        self.length = length
        self.iterations = 0
        self.yielded = 0

    def __iter__(self):
        if self.iterations:
            raise AssertionError("the stream was replayed")
        self.iterations += 1
        for step in range(self.length):
            self.yielded += 1
            sign = 1.0 if step % 2 == 0 else -1.0
            yield [sign], [0.5 * sign], [sign]


class OnlinePredictiveStateTests(unittest.TestCase):
    def test_streaming_work_is_linear_and_each_sample_is_consumed_once(self) -> None:
        learner = OnlinePredictiveState(
            observation_dim=1,
            action_dim=1,
            consequence_dim=1,
            max_dimension=1,
        )
        stream = _OnePassStream(2001)

        produced = sum(1 for _ in learner.update_many(stream))

        self.assertEqual(produced, stream.length)
        self.assertEqual(stream.iterations, 1)
        self.assertEqual(stream.yielded, stream.length)
        self.assertEqual(learner.steps_seen, stream.length)
        self.assertEqual(learner.residual_samples, stream.length // 2)

    def test_state_and_retained_storage_stay_bounded(self) -> None:
        learner = OnlinePredictiveState(
            observation_dim=2,
            action_dim=1,
            consequence_dim=2,
            max_dimension=2,
            min_residual_samples=16,
            state_clip=0.25,
        )
        allocated_bytes = learner.allocated_bytes
        array_shapes = {
            name: value.shape
            for name, value in vars(learner).items()
            if isinstance(value, np.ndarray)
        }
        dimensions = []

        for step in range(3000):
            sign = 1.0 if (step // 20) % 2 == 0 else -1.0
            update = learner.update(
                [1.0e6 * sign, -1.0e6 * sign],
                [1.0e6 * sign],
                [1.0e6 * sign, -2.0e6 * sign],
            )
            dimensions.append(update.dimension)
            self.assertLessEqual(update.state.size, learner.max_dimension)
            self.assertLessEqual(np.linalg.norm(update.state), 0.25 + 1.0e-12)

        final_shapes = {
            name: value.shape
            for name, value in vars(learner).items()
            if isinstance(value, np.ndarray)
        }
        self.assertEqual(learner.allocated_bytes, allocated_bytes)
        self.assertEqual(final_shapes, array_shapes)
        self.assertTrue(
            all(left <= right for left, right in zip(dimensions, dimensions[1:]))
        )
        self.assertFalse(hasattr(learner, "reset"))

        state_before = learner.state
        steps_before = learner.steps_seen
        learner.predict([0.0, 0.0], [0.0])
        np.testing.assert_array_equal(learner.state, state_before)
        self.assertEqual(learner.steps_seen, steps_before)

    def test_dimension_expands_only_for_certified_residual_rank(self) -> None:
        noise_learner = OnlinePredictiveState(
            observation_dim=0,
            action_dim=0,
            consequence_dim=2,
            max_dimension=2,
            min_residual_samples=24,
        )
        random = np.random.default_rng(41)
        for _ in range(2500):
            noise_learner.update([], [], random.choice([-1.0, 1.0], size=2))
        self.assertEqual(noise_learner.dimension, 0)
        self.assertEqual(noise_learner.certified_residual_rank, 0)
        self.assertFalse(noise_learner.predictive_residual_detected)

        rank_one_learner = OnlinePredictiveState(
            observation_dim=0,
            action_dim=0,
            consequence_dim=2,
            max_dimension=2,
            min_residual_samples=24,
        )
        expansion_events = []
        previous_dimension = 0
        for step in range(800):
            regime = 1.0 if (step // 30) % 2 == 0 else -1.0
            update = rank_one_learner.update([], [], [regime, 2.0 * regime])
            if update.expanded:
                expansion_events.append(
                    (
                        previous_dimension,
                        update.dimension,
                        update.certified_rank,
                        update.residual_detected,
                    )
                )
            previous_dimension = update.dimension

        self.assertEqual(expansion_events, [(0, 1, 1, True)])
        self.assertEqual(rank_one_learner.dimension, 1)
        self.assertEqual(rank_one_learner.basis.shape, (2, 1))

    def test_recovers_a_compact_state_for_a_persistent_hidden_regime(self) -> None:
        learner = OnlinePredictiveState(
            observation_dim=1,
            action_dim=1,
            consequence_dim=1,
            max_dimension=1,
            min_residual_samples=24,
        )
        records = []

        for step in range(800):
            regime = 1.0 if (step // 30) % 2 == 0 else -1.0
            action = 1.0 if step % 2 == 0 else -1.0
            consequence = regime + 0.25 * action
            update = learner.update([0.0], [action], [consequence])
            state = update.state[0] if update.dimension else 0.0
            records.append(
                (regime, action, consequence, update.prediction[0], state)
            )

        tail = np.asarray(records[-300:], dtype=np.float64)
        prediction_mse = float(np.mean((tail[:, 2] - tail[:, 3]) ** 2))
        action_only_mse = float(
            np.mean((tail[:, 2] - 0.25 * tail[:, 1]) ** 2)
        )
        state_correlation = abs(float(np.corrcoef(tail[:, 0], tail[:, 4])[0, 1]))

        self.assertEqual(learner.dimension, 1)
        self.assertLess(prediction_mse, 0.2)
        self.assertLess(prediction_mse, 0.25 * action_only_mse)
        self.assertGreater(state_correlation, 0.9)


if __name__ == "__main__":
    unittest.main()
