from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from causal_machine.process_dsl import (
    AllOf,
    CallEffect,
    Compare,
    CompareOp,
    ConditionalEffect,
    DSLValidationError,
    DelayedEffect,
    IncrementEffect,
    IsTrue,
    Not,
    ObjectBinding,
    ParameterBinding,
    Process,
    ProcessInvocation,
    ProcessProgram,
    Ref,
    SetEffect,
    Simulator,
    StochasticEffect,
    ToggleEffect,
    ValueType,
    Variable,
    WeightedOutcome,
    WorldState,
)


class ProcessDSLTests(unittest.TestCase):
    def test_typed_object_state_conditions_and_latent_observation(self) -> None:
        program = ProcessProgram(
            variables=(
                Variable("enabled", ValueType.BOOL, False),
                Variable(
                    "phase",
                    ValueType.DISCRETE,
                    "idle",
                    choices=("idle", "running"),
                ),
                Variable("count", ValueType.INT, 0, minimum=0, maximum=10),
                Variable("temperature", ValueType.FLOAT, 20.0, minimum=-50.0),
                Variable("cause", ValueType.DISCRETE, "none", ("none", "relay"), latent=True),
            ),
            processes=(
                Process(
                    "activate",
                    parameters=("device",),
                    condition=AllOf(
                        (
                            Not(IsTrue(Ref("enabled", "device"))),
                            Compare(Ref("temperature", "device"), ">=", 20.0),
                            Compare(Ref("phase", "device"), CompareOp.EQ, "idle"),
                        )
                    ),
                    effects=(
                        ToggleEffect(Ref("enabled", "device")),
                        SetEffect(Ref("phase", "device"), "running"),
                        IncrementEffect(Ref("count", "device"), 1),
                        SetEffect(Ref("cause", "device"), "relay"),
                    ),
                ),
            ),
        )
        simulator = Simulator(program, seed=7)
        state = simulator.initial_state(
            {
                "device-a": {"temperature": 21},
                "device-b": {"temperature": 30.0},
            }
        )

        result = simulator.execute(
            state,
            "activate",
            {"device": "device-a"},
        )

        self.assertTrue(result.fired)
        self.assertFalse(state.get("device-a", "enabled"))
        self.assertTrue(result.state.get("device-a", "enabled"))
        self.assertEqual(result.state.get("device-a", "phase"), "running")
        self.assertEqual(result.state.get("device-a", "count"), 1)
        self.assertFalse(result.state.get("device-b", "enabled"))
        self.assertNotIn("cause", simulator.observe(result.state)["device-a"])
        self.assertEqual(
            simulator.observe(result.state, include_latent=True)["device-a"]["cause"],
            "relay",
        )

        blocked = simulator.execute(
            result.state,
            "activate",
            {"device": "device-a"},
        )
        self.assertFalse(blocked.fired)
        self.assertEqual(blocked.state.get("device-a", "count"), 1)
        self.assertEqual(blocked.trace[0].kind, "guard_false")

    def test_invalid_programs_and_unknown_json_nodes_are_rejected(self) -> None:
        with self.subTest("typed assignment"):
            with self.assertRaisesRegex(DSLValidationError, "invalid for bool"):
                ProcessProgram(
                    variables=(Variable("enabled", ValueType.BOOL, False),),
                    processes=(
                        Process(
                            "break_type",
                            effects=(SetEffect(Ref("enabled"), "yes"),),
                        ),
                    ),
                )

        with self.subTest("unknown reference"):
            with self.assertRaisesRegex(DSLValidationError, "unknown variable"):
                ProcessProgram(
                    variables=(Variable("count", ValueType.INT, 0),),
                    processes=(
                        Process(
                            "bad_ref",
                            effects=(IncrementEffect(Ref("missing"), 1),),
                        ),
                    ),
                )

        with self.subTest("hierarchy cycle"):
            with self.assertRaisesRegex(DSLValidationError, "cycle"):
                ProcessProgram(
                    variables=(Variable("count", ValueType.INT, 0),),
                    processes=(
                        Process("left", effects=(CallEffect("right"),)),
                        Process("right", effects=(CallEffect("left"),)),
                    ),
                )

        with self.subTest("closed JSON node set"):
            valid = ProcessProgram(
                variables=(Variable("count", ValueType.INT, 0),),
                processes=(Process("noop"),),
            ).to_dict()
            valid["processes"][0]["effects"] = [
                {"kind": "python", "source": "raise SystemExit"}
            ]
            with self.assertRaisesRegex(DSLValidationError, "unknown effect kind"):
                ProcessProgram.from_json(json.dumps(valid))

    def test_delayed_effect_uses_discrete_time_and_preserves_input(self) -> None:
        program = ProcessProgram(
            variables=(
                Variable("status", ValueType.DISCRETE, "idle", ("idle", "working", "done")),
                Variable("count", ValueType.INT, 0),
            ),
            processes=(
                Process(
                    "start",
                    effects=(
                        SetEffect(Ref("status"), "working"),
                        DelayedEffect(
                            2,
                            (
                                SetEffect(Ref("status"), "done"),
                                IncrementEffect(Ref("count"), 1),
                            ),
                        ),
                    ),
                ),
            ),
        )
        simulator = Simulator(program)
        initial = simulator.initial_state({"job": {}})

        started = simulator.execute(initial, "start")
        self.assertEqual(initial.get("job", "status"), "idle")
        self.assertEqual(started.state.get("job", "status"), "working")
        self.assertEqual(len(started.state.pending), 1)
        self.assertEqual(started.state.pending[0].due_time, 2)

        first_tick = simulator.advance(started.state)
        self.assertFalse(first_tick.fired)
        self.assertEqual(first_tick.state.get("job", "status"), "working")
        second_tick = simulator.advance(first_tick.state)
        self.assertTrue(second_tick.fired)
        self.assertEqual(second_tick.state.get("job", "status"), "done")
        self.assertEqual(second_tick.state.get("job", "count"), 1)
        self.assertFalse(second_tick.state.pending)

    def test_stochastic_rollout_is_reproducible_under_seed(self) -> None:
        program = ProcessProgram(
            variables=(
                Variable("outcome", ValueType.DISCRETE, "unset", ("unset", "left", "right")),
                Variable("draws", ValueType.INT, 0),
            ),
            processes=(
                Process(
                    "draw",
                    effects=(
                        StochasticEffect(
                            (
                                WeightedOutcome(
                                    1.0,
                                    (SetEffect(Ref("outcome"), "left"),),
                                    "left",
                                ),
                                WeightedOutcome(
                                    3.0,
                                    (SetEffect(Ref("outcome"), "right"),),
                                    "right",
                                ),
                            )
                        ),
                        IncrementEffect(Ref("draws"), 1),
                    ),
                ),
            ),
        )
        invocations = ["draw"] * 20

        def sequence(seed: int) -> tuple[str, ...]:
            simulator = Simulator(program, seed=seed)
            initial = simulator.initial_state({"coin": {}})
            rollout = simulator.rollout(initial, invocations, ticks_per_step=0)
            self.assertEqual(rollout.final_state.get("coin", "draws"), 20)
            return tuple(
                event.detail for event in rollout.trace if event.kind == "stochastic"
            )

        self.assertEqual(sequence(91), sequence(91))
        self.assertNotEqual(sequence(91), sequence(92))

    def test_hierarchical_processes_bind_callee_object_parameters(self) -> None:
        program = ProcessProgram(
            variables=(
                Variable("charge", ValueType.INT, 0),
                Variable("ready", ValueType.BOOL, False),
            ),
            processes=(
                Process(
                    "charge_target",
                    parameters=("target",),
                    effects=(IncrementEffect(Ref("charge", "target"), 2),),
                ),
                Process(
                    "prepare",
                    parameters=("source", "destination"),
                    effects=(
                        CallEffect(
                            "charge_target",
                            (ParameterBinding("target", "destination"),),
                        ),
                        ConditionalEffect(
                            Compare(Ref("charge", "destination"), CompareOp.GE, 2),
                            (SetEffect(Ref("ready", "source"), True),),
                        ),
                    ),
                ),
            ),
            entrypoint="prepare",
        )
        simulator = Simulator(program)
        state = simulator.initial_state({"controller": {}, "battery": {}})
        invocation = ProcessInvocation(
            "prepare",
            (
                ObjectBinding("source", "controller"),
                ObjectBinding("destination", "battery"),
            ),
        )

        result = simulator.execute(state, invocation)

        self.assertEqual(result.state.get("battery", "charge"), 2)
        self.assertEqual(result.state.get("controller", "charge"), 0)
        self.assertTrue(result.state.get("controller", "ready"))
        self.assertGreater(program.complexity().hierarchy_bits, 0.0)

    def test_program_and_pending_state_round_trip_through_json(self) -> None:
        program = ProcessProgram(
            name="serialization_case",
            variables=(
                Variable("flag", ValueType.BOOL, False),
                Variable("score", ValueType.FLOAT, 0.0, minimum=0.0),
                Variable("hidden", ValueType.INT, 0, latent=True),
            ),
            processes=(
                Process(
                    "update",
                    condition=Not(IsTrue(Ref("flag"))),
                    effects=(
                        SetEffect(Ref("flag"), True),
                        DelayedEffect(3, (IncrementEffect(Ref("score"), 1.5),)),
                    ),
                ),
            ),
            entrypoint="update",
        )
        encoded = program.to_json()
        restored = ProcessProgram.from_json(encoded)

        self.assertEqual(restored, program)
        self.assertEqual(restored.to_json(), encoded)
        complexity = restored.complexity()
        self.assertAlmostEqual(
            complexity.total_bits,
            complexity.variable_bits
            + complexity.condition_bits
            + complexity.effect_bits
            + complexity.process_bits
            + complexity.hierarchy_bits,
        )
        mdl = restored.mdl(data_bits=12.5)
        self.assertEqual(mdl.model_bits, complexity.total_bits)
        self.assertEqual(mdl.total_bits, mdl.model_bits + 12.5)

        simulator = Simulator(restored, seed=3)
        pending_state = simulator.execute(
            simulator.initial_state({"item": {}})
        ).state
        restored_state = WorldState.from_json(pending_state.to_json())
        self.assertEqual(restored_state, pending_state)
        simulator.validate_state(restored_state)

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "process.json"
            program.save(path)
            loaded = ProcessProgram.load(path)
        self.assertEqual(loaded, program)


if __name__ == "__main__":
    unittest.main()
