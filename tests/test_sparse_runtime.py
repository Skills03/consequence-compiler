from __future__ import annotations

import unittest
from threading import Barrier

from causal_machine.sparse_runtime import (
    GLOBAL_ENTITY,
    Dependency,
    Mechanism,
    ReversibleBranch,
    SparseRuntime,
    StateDelta,
    StateKey,
)


class SparseRuntimeTests(unittest.TestCase):
    def test_1000_mechanism_graph_is_dense_equivalent_with_100x_fewer_ops(self) -> None:
        mechanisms: list[Mechanism] = []
        initial: dict[StateKey, int] = {}
        chain_count = 100
        chain_length = 10

        for chain in range(chain_count):
            source = StateKey(f"source-{chain}", "value")
            initial[source] = chain
            for step in range(chain_length):
                output = StateKey(f"chain-{chain}", f"step-{step}")

                def evaluate(state, source=source, output=output):
                    return {output: state[source] + 1}

                mechanisms.append(
                    Mechanism(
                        f"chain-{chain:03d}-step-{step:02d}",
                        dependencies=(source,),
                        outputs=(output,),
                        evaluator=evaluate,
                        operation_count=3,
                    )
                )
                source = output

        runtime = SparseRuntime(mechanisms, initial)
        changed_source = StateKey("source-37", "value")
        event = StateDelta.set(changed_source.entity, changed_source.variable, 1_000)

        dense = runtime.evaluate_dense(event)
        sparse = runtime.apply_deltas(event)

        self.assertEqual(dense.state.to_flat(), sparse.state.to_flat())
        self.assertEqual(dense.metrics.mechanism_evaluations, 1_000)
        self.assertEqual(sparse.metrics.mechanism_evaluations, chain_length)
        self.assertEqual(dense.metrics.operation_count, 3_000)
        self.assertEqual(sparse.metrics.operation_count, 30)
        self.assertGreaterEqual(
            dense.metrics.operation_count // sparse.metrics.operation_count,
            10,
        )

    def test_entity_and_variable_dependency_indexes_schedule_only_matches(self) -> None:
        entity_output = StateKey("derived", "account-1-total")
        variable_output = StateKey("derived", "all-load")

        def entity_total(state):
            return {
                entity_output: sum(state.select(entity="account-1").values())
            }

        def variable_total(state):
            return {
                variable_output: sum(state.select(variable="load").values())
            }

        runtime = SparseRuntime(
            (
                Mechanism(
                    "entity-total",
                    dependencies=(Dependency.for_entity("account-1"),),
                    outputs=(entity_output,),
                    evaluator=entity_total,
                ),
                Mechanism(
                    "variable-total",
                    dependencies=(Dependency.for_variable("load"),),
                    outputs=(variable_output,),
                    evaluator=variable_total,
                ),
            ),
            {
                "account-1": {"balance": 10, "load": 2},
                "account-2": {"balance": 20, "load": 3},
            },
        )

        self.assertEqual(
            runtime.dependency_index.by_entity["account-1"],
            ("entity-total",),
        )
        self.assertEqual(
            runtime.dependency_index.by_variable["load"],
            ("variable-total",),
        )
        self.assertEqual(
            runtime.dependencies_for("account-1", "load"),
            ("entity-total", "variable-total"),
        )

        event = StateDelta.set("account-1", "balance", 11)
        dense = runtime.evaluate_dense(event)
        sparse = runtime.apply_deltas(event)

        self.assertEqual(dense.state.to_flat(), sparse.state.to_flat())
        self.assertEqual(sparse.evaluated_programs, ("entity-total",))
        self.assertEqual(sparse.metrics.operation_count, 1)

    def test_versioned_cache_hits_and_invalidates_exactly(self) -> None:
        calls: list[int] = []
        source = StateKey(GLOBAL_ENTITY, "source")
        output = StateKey(GLOBAL_ENTITY, "double")

        def double(state):
            calls.append(state[source])
            return {output: state[source] * 2}

        runtime = SparseRuntime(
            (
                Mechanism(
                    "double",
                    dependencies=(source,),
                    outputs=(output,),
                    evaluator=double,
                    operation_count=7,
                ),
            ),
            {"source": 2},
        )
        self.assertEqual(calls, [2])

        cached = runtime.evaluate_programs(("double",))
        self.assertEqual(cached.metrics.cache_hits, 1)
        self.assertEqual(cached.metrics.mechanism_evaluations, 0)
        self.assertEqual(cached.metrics.operation_count, 0)
        self.assertEqual(calls, [2])

        version = runtime.version(source)
        no_change = runtime.apply_deltas({"source": 2})
        self.assertEqual(no_change.metrics.scheduled_mechanisms, 0)
        self.assertEqual(runtime.version(source), version)

        invalidated = runtime.apply_deltas({"source": 3})
        self.assertEqual(invalidated.metrics.cache_misses, 1)
        self.assertEqual(invalidated.metrics.operation_count, 7)
        self.assertEqual(invalidated.state[output], 6)
        self.assertGreater(runtime.version(source), version)
        self.assertEqual(calls, [2, 3])

        self.assertEqual(runtime.invalidate_cache("double"), 1)
        explicit = runtime.evaluate_programs(("double",))
        self.assertEqual(explicit.metrics.cache_misses, 1)
        self.assertEqual(explicit.metrics.operation_count, 7)
        self.assertEqual(calls, [2, 3, 3])

    def test_unchanged_output_stops_transitive_propagation(self) -> None:
        source = StateKey("input", "value")
        parity = StateKey("derived", "parity")
        score = StateKey("derived", "score")
        runtime = SparseRuntime(
            (
                Mechanism(
                    "parity",
                    dependencies=(source,),
                    outputs=(parity,),
                    evaluator=lambda state: {parity: state[source] % 2},
                ),
                Mechanism(
                    "score",
                    dependencies=(parity,),
                    outputs=(score,),
                    evaluator=lambda state: {score: state[parity] * 10},
                ),
            ),
            {source: 1},
        )
        event = StateDelta.set("input", "value", 3)

        dense = runtime.evaluate_dense(event)
        sparse = runtime.apply_deltas(event)

        self.assertEqual(dense.state.to_flat(), sparse.state.to_flat())
        self.assertEqual(sparse.evaluated_programs, ("parity",))
        self.assertEqual(sparse.metrics.operation_count, 1)

    def test_parallel_reversible_branches_are_bounded_ordered_and_isolated(self) -> None:
        source = StateKey(GLOBAL_ENTITY, "source")
        output = StateKey(GLOBAL_ENTITY, "square")
        branch_barrier = Barrier(2, timeout=5)
        parallel_phase = False

        def square(state):
            if parallel_phase:
                branch_barrier.wait()
            return {output: state[source] ** 2}

        runtime = SparseRuntime(
            (
                Mechanism(
                    "square",
                    dependencies=(source,),
                    outputs=(output,),
                    evaluator=square,
                    operation_count=5,
                ),
            ),
            {"source": 2},
            max_workers=4,
        )
        base = runtime.snapshot().to_flat()
        branches = tuple(
            ReversibleBranch(
                f"branch-{index}",
                {"source": value},
            )
            for index, value in enumerate((7, 3, 9, 4, 6, 5))
        )

        parallel_phase = True
        first = runtime.evaluate_branches(branches, max_workers=2)
        second = runtime.evaluate_branches(branches, max_workers=2)

        self.assertEqual(
            tuple(result.branch_id for result in first),
            tuple(branch.branch_id for branch in branches),
        )
        self.assertEqual(
            tuple(result.state[output] for result in first),
            (49, 9, 81, 16, 36, 25),
        )
        self.assertEqual(
            tuple(result.state.to_flat() for result in first),
            tuple(result.state.to_flat() for result in second),
        )
        self.assertEqual(runtime.snapshot().to_flat(), base)
        self.assertEqual(runtime.last_branch_metrics.branch_count, len(branches))
        self.assertEqual(runtime.last_branch_metrics.worker_limit, 2)
        self.assertEqual(runtime.last_branch_metrics.peak_parallelism, 2)
        self.assertEqual(runtime.last_branch_metrics.operation_count, 30)
        self.assertTrue(all(result.metrics.operation_count == 5 for result in first))


if __name__ == "__main__":
    unittest.main()
