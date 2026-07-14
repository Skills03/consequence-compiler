from __future__ import annotations

from consequence_demo import build_submission, render_visual


def test_consequence_demo_offline_builds_visual() -> None:
    summary = build_submission(
        env_file=None,  # type: ignore[arg-type]
        model="offline",
        seed=20260714,
        facts=64,
        noops=24,
        note="",
        offline_fixture=True,
    )
    page = render_visual(summary)

    assert summary["answer_after_erasure"] == "cedar delta"
    assert summary["paraphrase_gate"]["active"]["answer_accuracy"] == 1.0
    assert "The Model That Compiles Itself Away" in page
    assert "cedar delta" in page
    assert "0 false NOOPs" in page
