r"""One-command consequence demo packager.

Default:

    python .\consequence_demo.py

It runs the live OpenAI normalization step, compiles consequences into exact
state, writes a JSON summary, and renders a static visual demo HTML file.
"""

from __future__ import annotations

import argparse
import html
import json
from pathlib import Path
from typing import Any

from openai_live_compiler_demo import (
    DEFAULT_ENV_FILE,
    DEFAULT_MODEL,
    MESSY_NOTE,
    compile_payload,
    load_env_file,
    normalize_with_openai,
)


OFFLINE_PAYLOAD = {
    "statements": [
        "merge identity amber alias with amber axis",
        "put blue bridge under amber axis custody",
        "send blue bridge toward cedar delta",
        "ignore claim amber axis owns blue bridge",
    ],
    "query": "which destination follows the object kept by amber alias",
}


def e(value: object) -> str:
    return html.escape(str(value), quote=True)


def metric(label: str, value: object, tone: str = "") -> str:
    return (
        f'<div class="metric {tone}">'
        f'<span>{e(label)}</span><strong>{e(value)}</strong></div>'
    )


def render_actions(summary: dict[str, Any]) -> str:
    rows: list[str] = []
    for index, row in enumerate(summary["compiled_actions"], 1):
        compiled = row["compiled"]
        tone = "noop" if compiled == "NOOP" else "write"
        rows.append(
            '<article class="action-row">'
            f'<div class="step-num">{index}</div>'
            '<div class="statement">'
            f'<span class="label">Text</span><p>{e(row["text"])}</p>'
            '</div>'
            '<div class="effect syntax">'
            '<span class="label">Syntax</span>'
            f'<code>{e(row["passive"])}</code>'
            '</div>'
            f'<div class="effect {tone}">'
            '<span class="label">Compiled</span>'
            f'<code>{e(compiled)}</code>'
            '</div>'
            '</article>'
        )
    return "\n".join(rows)


def render_state(summary: dict[str, Any]) -> str:
    state = summary["compiled_state_after_transcript_erased"]
    blocks: list[str] = []
    for name, mapping in state.items():
        lines = "".join(
            f"<li><b>{e(key)}</b><span>{e(value)}</span></li>"
            for key, value in mapping.items()
        )
        blocks.append(
            f'<section class="state-block"><h3>{e(name)}</h3><ul>{lines}</ul></section>'
        )
    return "\n".join(blocks)


def render_gate(summary: dict[str, Any]) -> str:
    gate = summary["paraphrase_gate"]
    passive = gate["passive"]
    active = gate["active"]
    rows = (
        ("Passive syntax", passive, "bad"),
        ("Consequence compiled", active, "good"),
    )
    cells: list[str] = []
    for label, data, tone in rows:
        cells.append(
            f'<tr class="{tone}">'
            f"<th>{e(label)}</th>"
            f"<td>{str(data['heap_isomorphic']).lower()}</td>"
            f"<td>{data['false_noop_writes']}</td>"
            f"<td>{data['positive_exact_answers']} / {data['positive_queries']}</td>"
            f"<td>{data['exact_answers']} / {data['queries']}</td>"
            "</tr>"
        )
    return "\n".join(cells)


def render_visual(summary: dict[str, Any]) -> str:
    live = summary.get("openai_live_step") or {}
    usage = live.get("usage") if isinstance(live, dict) else None
    total_tokens = usage.get("total_tokens") if isinstance(usage, dict) else "offline"
    model = live.get("model") if isinstance(live, dict) else "offline fixture"
    gate = summary["paraphrase_gate"]
    active = gate["active"]
    passive = gate["passive"]
    answer = summary["answer_after_erasure"]
    html_text = f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>The Model That Compiles Itself Away</title>
  <style>
    :root {{
      --ink: #17211c;
      --muted: #5e6863;
      --paper: #f7f6f2;
      --panel: #ffffff;
      --line: #d8ddd6;
      --blue: #22577a;
      --green: #1d7c4d;
      --red: #a33b2f;
      --gold: #b67816;
      --slate: #2f3742;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      font-family: Inter, ui-sans-serif, system-ui, -apple-system, Segoe UI, Arial, sans-serif;
      background: var(--paper);
      color: var(--ink);
      letter-spacing: 0;
    }}
    main {{ max-width: 1180px; margin: 0 auto; padding: 28px 20px 42px; }}
    header {{
      display: grid;
      grid-template-columns: minmax(0, 1.35fr) minmax(280px, .65fr);
      gap: 20px;
      align-items: stretch;
      min-height: 280px;
    }}
    .title-band, .live-panel, .section, .action-row, .state-block {{
      background: var(--panel);
      border: 1px solid var(--line);
      border-radius: 8px;
    }}
    .title-band {{
      padding: 28px;
      display: flex;
      flex-direction: column;
      justify-content: space-between;
      overflow: hidden;
      position: relative;
    }}
    .title-band:after {{
      content: "";
      position: absolute;
      right: 28px;
      bottom: 28px;
      width: min(260px, 34%);
      aspect-ratio: 1;
      border: 1px solid #c7d1ca;
      background:
        linear-gradient(90deg, transparent 48%, #c7d1ca 48% 52%, transparent 52%),
        linear-gradient(0deg, transparent 48%, #c7d1ca 48% 52%, transparent 52%),
        repeating-linear-gradient(45deg, #eef2ee 0 8px, #ffffff 8px 16px);
      opacity: .95;
    }}
    h1 {{ font-size: clamp(2.4rem, 6vw, 5.2rem); line-height: .94; margin: 0 0 18px; max-width: 760px; }}
    h2 {{ font-size: 1.12rem; margin: 0 0 14px; }}
    h3 {{ font-size: .92rem; margin: 0 0 10px; color: var(--muted); text-transform: uppercase; }}
    p {{ margin: 0; line-height: 1.45; }}
    .claim {{ font-size: 1.18rem; max-width: 650px; color: #303a35; position: relative; z-index: 1; }}
    .tagline {{ display: flex; gap: 10px; flex-wrap: wrap; margin-top: 28px; position: relative; z-index: 1; }}
    .tagline span {{
      border: 1px solid var(--line);
      background: #fbfbf8;
      border-radius: 999px;
      padding: 8px 12px;
      font-size: .86rem;
      color: var(--muted);
    }}
    .live-panel {{ padding: 22px; display: grid; gap: 12px; align-content: start; }}
    .metric {{ display: grid; gap: 4px; padding: 12px; border-left: 4px solid var(--slate); background: #f8faf8; border-radius: 6px; min-height: 74px; }}
    .metric span {{ color: var(--muted); font-size: .82rem; text-transform: uppercase; }}
    .metric strong {{ font-size: 1.18rem; overflow-wrap: anywhere; }}
    .metric.good {{ border-color: var(--green); }}
    .metric.bad {{ border-color: var(--red); }}
    .metric.gold {{ border-color: var(--gold); }}
    .flow {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; margin: 20px 0; }}
    .flow-node {{
      background: var(--slate);
      color: white;
      border-radius: 8px;
      padding: 16px;
      min-height: 108px;
      display: grid;
      align-content: space-between;
      border: 1px solid #20262d;
    }}
    .flow-node:nth-child(2) {{ background: var(--blue); }}
    .flow-node:nth-child(3) {{ background: var(--green); }}
    .flow-node span {{ opacity: .75; font-size: .78rem; text-transform: uppercase; }}
    .flow-node strong {{ font-size: 1.02rem; }}
    .section {{ padding: 22px; margin-top: 20px; }}
    .actions {{ display: grid; gap: 10px; }}
    .action-row {{
      display: grid;
      grid-template-columns: 44px minmax(220px, 1.4fr) minmax(170px, .8fr) minmax(170px, .8fr);
      gap: 12px;
      padding: 12px;
      align-items: stretch;
    }}
    .step-num {{
      width: 36px;
      height: 36px;
      display: grid;
      place-items: center;
      border-radius: 50%;
      background: #edf1ed;
      color: var(--muted);
      font-weight: 700;
    }}
    .statement, .effect {{
      min-width: 0;
      display: grid;
      gap: 6px;
      align-content: start;
      padding: 10px;
      border-radius: 6px;
      background: #f9faf8;
      border: 1px solid #ebeee9;
    }}
    .label {{ color: var(--muted); font-size: .72rem; text-transform: uppercase; }}
    code {{ white-space: normal; overflow-wrap: anywhere; font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: .91rem; }}
    .syntax code {{ color: var(--red); }}
    .write code {{ color: var(--green); }}
    .noop code {{ color: var(--gold); }}
    .state-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 14px; }}
    .state-block {{ padding: 14px; min-height: 150px; }}
    ul {{ list-style: none; padding: 0; margin: 0; display: grid; gap: 8px; }}
    li {{ display: grid; grid-template-columns: minmax(0, 1fr) minmax(0, 1fr); gap: 8px; align-items: center; }}
    li b, li span {{ overflow-wrap: anywhere; }}
    li span {{ color: var(--green); }}
    .answer-band {{
      margin-top: 14px;
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 14px;
      align-items: center;
      border: 1px solid #c8d7cd;
      background: #f1f7f2;
      border-radius: 8px;
      padding: 16px;
    }}
    .answer-band strong {{ font-size: 1.5rem; color: var(--green); }}
    table {{ width: 100%; border-collapse: collapse; overflow: hidden; border-radius: 8px; }}
    th, td {{ border-bottom: 1px solid var(--line); padding: 12px; text-align: left; }}
    th {{ width: 30%; }}
    tr.good td, tr.good th {{ background: #f2f8f3; }}
    tr.bad td, tr.bad th {{ background: #fff6f3; }}
    .boundary {{ color: var(--muted); font-size: .96rem; margin-top: 12px; }}
    @media (max-width: 860px) {{
      main {{ padding: 14px; }}
      header, .flow, .state-grid, .action-row, .answer-band {{ grid-template-columns: 1fr; }}
      .title-band:after {{ display: none; }}
      h1 {{ font-size: 2.8rem; }}
      th, td {{ display: block; width: 100%; }}
      td {{ padding-top: 4px; }}
    }}
  </style>
</head>
<body>
<main>
  <header>
    <section class="title-band">
      <div>
        <h1>The Model That Compiles Itself Away</h1>
        <p class="claim">OpenAI reads messy text once. Verified consequences become executable state. The transcript is erased; the answer still survives.</p>
      </div>
      <div class="tagline">
        <span>live API step</span><span>exact state</span><span>0 false NOOPs</span><span>honest boundary</span>
      </div>
    </section>
    <aside class="live-panel">
      {metric("OpenAI model", model, "gold")}
      {metric("API tokens", total_tokens, "gold")}
      {metric("Exact gate", f"{active['exact_answers']} / {active['queries']}", "good")}
      {metric("False NOOP writes", active["false_noop_writes"], "good")}
    </aside>
  </header>

  <section class="flow">
    <div class="flow-node"><span>Step 1</span><strong>Model normalizes messy language</strong></div>
    <div class="flow-node"><span>Step 2</span><strong>Compiler stores verified consequences</strong></div>
    <div class="flow-node"><span>Step 3</span><strong>Transcript deleted, state answers</strong></div>
  </section>

  <section class="section">
    <h2>Compiled Consequences</h2>
    <div class="actions">{render_actions(summary)}</div>
  </section>

  <section class="section">
    <h2>State After Erasure</h2>
    <div class="state-grid">{render_state(summary)}</div>
    <div class="answer-band">
      <p>{e(summary["query_after_erasure"])}</p>
      <strong>{e(answer)}</strong>
    </div>
  </section>

  <section class="section">
    <h2>Held-Out Paraphrase Gate</h2>
    <table>
      <thead>
        <tr><th>System</th><th>Heap exact</th><th>False NOOPs</th><th>Positive answers</th><th>All answers</th></tr>
      </thead>
      <tbody>{render_gate(summary)}</tbody>
    </table>
    <p class="boundary">{e(summary["claim_boundary"])}</p>
    <p class="boundary">Passive syntax wrote {passive['false_noop_writes']} false NOOP effects. Consequence compilation wrote {active['false_noop_writes']}.</p>
  </section>
</main>
</body>
</html>
"""
    return html_text


def build_submission(
    *,
    env_file: Path,
    model: str,
    seed: int,
    facts: int,
    noops: int,
    note: str,
    offline_fixture: bool,
) -> dict[str, Any]:
    api_metadata = None
    if offline_fixture:
        payload = OFFLINE_PAYLOAD
    else:
        values = load_env_file(env_file)
        if not values.get("OPENAI_API_KEY"):
            raise RuntimeError(f"OPENAI_API_KEY not found in {env_file}")
        payload, api_metadata = normalize_with_openai(model=model, note=note)

    summary = compile_payload(
        payload,
        seed=seed,
        facts=facts,
        noops=noops,
        api_metadata=api_metadata,
    )
    if summary["answer_after_erasure"] != "cedar delta":
        raise RuntimeError("compiled answer invariant failed")
    active = summary["paraphrase_gate"]["active"]
    if active["answer_accuracy"] != 1.0 or active["false_noop_writes"] != 0:
        raise RuntimeError("held-out consequence gate invariant failed")
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--seed", type=int, default=20260714)
    parser.add_argument("--facts", type=int, default=256)
    parser.add_argument("--noops", type=int, default=96)
    parser.add_argument("--note", default=MESSY_NOTE)
    parser.add_argument("--offline-fixture", action="store_true")
    parser.add_argument(
        "--summary",
        type=Path,
        default=Path("data/consequence_demo_summary.json"),
    )
    parser.add_argument(
        "--visual",
        type=Path,
        default=Path("data/consequence_visual_demo.html"),
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = build_submission(
        env_file=args.env_file,
        model=args.model,
        seed=args.seed,
        facts=args.facts,
        noops=args.noops,
        note=args.note,
        offline_fixture=args.offline_fixture,
    )
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    args.visual.parent.mkdir(parents=True, exist_ok=True)
    args.summary.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    args.visual.write_text(render_visual(summary), encoding="utf-8")

    live = summary.get("openai_live_step") or {}
    model = live.get("model", "offline fixture") if isinstance(live, dict) else "offline fixture"
    active = summary["paraphrase_gate"]["active"]
    print("CONSEQUENCE DEMO READY")
    print(f"model: {model}")
    print(f"answer after erasure: {summary['answer_after_erasure']}")
    print(
        "held-out gate: "
        f"{active['exact_answers']} / {active['queries']} exact, "
        f"{active['false_noop_writes']} false NOOPs"
    )
    print(f"summary: {args.summary}")
    print(f"visual:  {args.visual}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
