"""Offline HTML reports and a CSV decision log. Candidate source is read, never run."""

import csv
from datetime import datetime
import difflib
from html import escape
import json
import os
from pathlib import Path
import re
from urllib.parse import quote
from zoneinfo import ZoneInfo


ROLES = ("discriminator", "generator")
DECISIONS = {
    "baseline": "Baseline", "accepted": "Accepted", "rejected": "Not selected",
    "evaluation_failed": "Failed", "validated": "Awaiting evaluation", "failed": "Failed",
}
METRIC_EXPLANATION = (
    "Binary cross-entropy (BCE) measures D's classification error and confidence. "
    "D tries to lower BCE; G tries to raise it. A D that always predicts 0.5 has "
    "BCE = log(2), approximately 0.693147. This value is not an accuracy percentage. "
    "Selection loss is BCE for D and negative BCE for G; lower selection loss is "
    "better for both agents. A negative G loss is expected."
)
DECISION_EXPLANATION = (
    "Accepted: the candidate passed validation and strictly improved selection loss. "
    "Not selected: the candidate passed validation, but tied or scored worse; the "
    "previous version stays active. Failed: generation, validation, or execution did "
    "not complete, so no successful score is claimed."
)


def h(value) -> str:
    return escape(str(value), quote=True)


def number(value) -> str:
    return "Not recorded" if value is None else f"{float(value):.10g}"


def local_time(value: str | None) -> str:
    if not value:
        return "Not recorded"
    try:
        return datetime.fromisoformat(value).astimezone(ZoneInfo("Europe/Stockholm")).strftime("%Y-%m-%d %H:%M:%S %Z")
    except ValueError:
        return value


def link(page: Path, target: Path, label: str) -> str:
    relative = quote(os.path.relpath(target, page.parent).replace(os.sep, "/"), safe="/")
    return f'<a href="{h(relative)}">{h(label)}</a>'


def document(title: str, body: str) -> str:
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{h(title)}</title><style>
:root{{font-family:system-ui,sans-serif;color:#172131;background:#f3f5f8;line-height:1.55}}
body{{max-width:1480px;margin:32px auto;padding:0 24px 60px}}h1{{line-height:1.2;font-size:30px}}h2{{margin-top:0}}
section,.card{{background:white;border:1px solid #dce2e9;border-radius:12px;padding:24px;margin:20px 0}}
.cards{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:16px}}.cards .card{{margin:0}}
.muted{{color:#526075}}.value{{font-size:26px;font-weight:650}}a{{color:#174cbe;overflow-wrap:anywhere}}
.scroll{{overflow-x:auto}}table{{border-collapse:collapse;width:100%;font-size:14px}}th,td{{padding:12px;text-align:left;border-bottom:1px solid #e4e9ef;vertical-align:top}}
th{{background:#f5f7fa;white-space:nowrap}}td small{{display:block;color:#526075}}code,pre{{font-family:ui-monospace,monospace;font-size:13px}}
pre{{overflow:auto;white-space:pre;background:#111b2b;color:#e3eaf4;padding:18px;border-radius:8px}}
pre .add{{color:#91ecb6}}pre .remove{{color:#ffb1b1}}pre .context{{color:#9bc8ff}}
.badge{{display:inline-block;border-radius:20px;padding:2px 10px;background:#e8edf5;font-size:12px;font-weight:650;white-space:nowrap}}
.accepted,.baseline{{background:#e2f5e9;color:#155a32}}.rejected{{background:#fff1cf;color:#765008}}.failed,.evaluation_failed{{background:#ffe5e5;color:#8f2525}}
.note{{border-left:4px solid #3b6cc3;padding-left:16px}}.filters{{display:flex;flex-wrap:wrap;gap:12px;margin:16px 0}}
input,select{{font:inherit;border:1px solid #bcc8d8;border-radius:6px;padding:8px}}input{{min-width:260px;flex:1}}
summary{{cursor:pointer;font-weight:600}}details{{margin:16px 0}}.lineage{{overflow-wrap:anywhere}}
@media print{{body{{background:white}}.filters{{display:none}}section,.card{{break-inside:avoid}}}}
</style></head><body>{body}
<script>
const controls = [...document.querySelectorAll('.filters input,.filters select')];
function filterRows() {{
  const search = (document.querySelector('#search')?.value || '').toLowerCase();
  const role = document.querySelector('#role')?.value || '';
  const status = document.querySelector('#status')?.value || '';
  for (const row of document.querySelectorAll('tr[data-role]')) {{
    row.hidden = !(row.textContent.toLowerCase().includes(search) &&
      (!role || row.dataset.role === role) && (!status || row.dataset.status === status));
  }}
}}
controls.forEach(control => control.addEventListener('input', filterRows));
</script></body></html>'''


def source_path(root: Path, run_id: str, role: str, record: dict) -> Path:
    name = record["file"]
    folder = root / "agents" / role / "history" / run_id
    path = folder / name
    if Path(name).name != name or path.resolve().parent != folder.resolve():
        raise ValueError("Source paths must stay inside their agent history")
    return path


def source_changes(root: Path, run_id: str, role: str, key: str, history: dict) -> dict:
    record = history["implementations"][key]
    path = source_path(root, run_id, role, record)
    source = path.read_text() if path.is_file() else "# Source file is unavailable.\n"
    parent = history["implementations"].get(record.get("parent"))
    parent_path = source_path(root, run_id, role, parent) if parent else None
    before = parent_path.read_text() if parent_path and parent_path.is_file() else ""
    diff = list(difflib.unified_diff(before.splitlines(), source.splitlines(),
                                    fromfile=parent["file"] if parent else "/dev/null",
                                    tofile=record["file"], lineterm=""))
    added = sum(line.startswith("+") and not line.startswith("+++") for line in diff)
    removed = sum(line.startswith("-") and not line.startswith("---") for line in diff)
    return {"source": source, "diff": diff, "added": added, "removed": removed, "path": path}


def comparison_for(role: str, key: str, history: dict) -> dict:
    """Older runs lack decision snapshots; recover only recorded, comparable values."""
    record = history["implementations"][key]
    if record.get("comparison"):
        return record["comparison"]
    candidate = next((item for item in record.get("evaluations", []) if item.get("purpose") == "candidate"), None)
    parent = history["implementations"].get(record.get("parent"), {})
    incumbent = None
    if candidate:
        incumbent = next((item for item in reversed(parent.get("evaluations", []))
            if item.get("phase") == role and item.get("cycle") == candidate.get("cycle")
            and item.get("opponent_revision") == candidate.get("opponent_revision")
            and item.get("iteration", 0) < candidate.get("iteration", 0)), None)
    before_loss = incumbent.get("objective_loss") if incumbent else None
    after_loss = candidate.get("objective_loss") if candidate else None
    return {
        "incumbent": record.get("parent"),
        "incumbent_metrics": incumbent.get("metrics", {}) if incumbent else {},
        "candidate_metrics": candidate.get("metrics", {}) if candidate else {},
        "incumbent_loss": before_loss, "candidate_loss": after_loss,
        "loss_change": after_loss - before_loss if before_loss is not None and after_loss is not None else None,
        "opponent_revision": candidate.get("opponent_revision") if candidate else None,
    }


def report_rows(state: dict, histories: dict) -> list[dict]:
    rows = []
    metric = state["metric"]
    for role, history in histories.items():
        implementations = history.get("implementations", {})
        for key, record in implementations.items():
            comparison = comparison_for(role, key, history)
            first = (record.get("evaluations") or [{}])[0]
            after_metric = comparison.get("candidate_metrics", {}).get(metric)
            after_loss = comparison.get("candidate_loss")
            if record.get("status") == "baseline":
                after_metric, after_loss = first.get("metrics", {}).get(metric), first.get("objective_loss")
            failure = next((item for item in reversed(history.get("failures", [])) if item.get("implementation") == key), {})
            opponent = "generator" if role == "discriminator" else "discriminator"
            opponent_file = next((item["file"] for item in histories[opponent].get("implementations", {}).values()
                                  if item.get("sha256") == comparison.get("opponent_revision")), "")
            rows.append({
                "role": role, "key": key, "candidate_file": record["file"],
                "cycle": record.get("cycle", 0), "iteration": record.get("iteration", 0),
                "attempt": record.get("attempt", 0) + 1, "status": record.get("status", "validated"),
                "current": key == history.get("current"),
                "parent_file": implementations.get(record.get("parent"), {}).get("file", ""),
                "opponent_file": comparison.get("opponent_file") or failure.get("opponent_file") or opponent_file or first.get("opponent_file", ""),
                "metric_name": metric,
                "incumbent_metric": comparison.get("incumbent_metrics", {}).get(metric),
                "candidate_metric": after_metric,
                "incumbent_loss": comparison.get("incumbent_loss"), "candidate_loss": after_loss,
                "loss_change": comparison.get("loss_change"),
                "reason": record.get("decision_reason") or failure.get("error") or "",
                "stage": failure.get("stage", ""), "at": record.get("created_at"),
                "elapsed_seconds": record.get("elapsed_seconds"),
            })
        # Invalid submissions have no published Python file and must not disappear.
        for failure in history.get("failures", []):
            if failure.get("implementation"):
                continue
            rows.append({
                "role": role, "key": None, "candidate_file": failure.get("candidate_file", "Not published"),
                "cycle": failure.get("cycle", 0), "iteration": failure.get("iteration", 0),
                "attempt": failure.get("attempt", 0) + 1, "status": "failed", "current": False,
                "parent_file": failure.get("incumbent_file", ""), "opponent_file": failure.get("opponent_file", ""),
                "metric_name": metric, "incumbent_metric": None, "candidate_metric": None,
                "incumbent_loss": None, "candidate_loss": None, "loss_change": None,
                "reason": failure.get("error", ""), "stage": failure.get("stage", ""),
                "at": failure.get("at"), "elapsed_seconds": failure.get("elapsed_seconds"),
            })
    return sorted(rows, key=lambda row: (row["cycle"], ROLES.index(row["role"]), row["iteration"], row["attempt"]))


def metric_note(metric: str) -> str:
    return METRIC_EXPLANATION if metric == "binary_cross_entropy" else (
        f"The configured metric is {metric}. Selection uses its objective(role, score) function; "
        "lower selection loss is better. No BCE-specific direction or chance value is assumed."
    )


def selected_pair_score(state: dict, histories: dict):
    current = {role: histories[role].get("current") for role in ROLES}
    for evaluation in reversed(state.get("evaluations", [])):
        if evaluation.get("pair") == current:
            return evaluation.get("metrics", {}).get(state["metric"])
    # Legacy histories still identify opponents by their source hashes.
    d_record = histories["discriminator"].get("implementations", {}).get(current["discriminator"], {})
    g_record = histories["generator"].get("implementations", {}).get(current["generator"], {})
    if g_record.get("sha256"):
        for evaluation in reversed(d_record.get("evaluations", [])):
            if evaluation.get("opponent_revision") == g_record["sha256"]:
                return evaluation.get("metrics", {}).get(state["metric"])
    return None


def write_reports(root: Path, state: dict, histories: dict) -> Path:
    """Update the combined report, one report per artifact, and a decision CSV."""
    root = Path(root).resolve()
    run_id = state["run_id"]
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Invalid run ID")
    folder = root / "runs" / run_id
    folder.mkdir(parents=True, exist_ok=True)
    main_page = folder / "report.html"
    rows = report_rows(state, histories)
    pages, changes = {}, {}
    for row in rows:
        if row["key"] is None:
            continue
        role, key = row["role"], row["key"]
        if not re.fullmatch(r"[A-Za-z0-9_-]+", key):
            raise ValueError("Invalid implementation ID")
        page = folder / "reports" / role / f"{key}.html"
        page.parent.mkdir(parents=True, exist_ok=True)
        pages[role, key] = page
        changes[role, key] = source_changes(root, run_id, role, key, histories[role])

    table_rows = []
    for row in rows:
        role, key = row["role"], row["key"]
        badge = DECISIONS.get(row["status"], row["status"])
        name = link(main_page, pages[role, key], row["candidate_file"]) if key else h(row["candidate_file"])
        selected = ' <span class="badge accepted">Current</span>' if row["current"] else ""
        change = changes.get((role, key))
        change_label = f"+{change['added']} / -{change['removed']} lines" if change else "No validated file"
        table_rows.append(f'''<tr data-role="{h(role)}" data-status="{h(row['status'])}">
<td>{name}{selected}<small>{h(role)}</small></td>
<td>{row['cycle']} / {row['iteration']} / {row['attempt']}</td>
<td>{h(row['parent_file'] or 'Initial baseline')}<small>Frozen: {h(row['opponent_file'] or 'See evaluation history')}</small></td>
<td>{number(row['incumbent_metric'])} → {number(row['candidate_metric'])}</td>
<td>{number(row['incumbent_loss'])} → {number(row['candidate_loss'])}</td>
<td><span class="badge {h(row['status'])}">{h(badge)}</span><small>{h(row['reason'])}</small></td>
<td>{h(change_label)}</td></tr>''')
        if not key:
            continue
        page, change = pages[role, key], changes[role, key]
        record = histories[role]["implementations"][key]
        colored = []
        for line in change["diff"]:
            css = "add" if line.startswith("+") else "remove" if line.startswith("-") else "context" if line.startswith("@@") else ""
            colored.append(f'<span class="{css}">{h(line)}</span>')
        evaluation_rows = "".join(f'''<tr><td>{h(item.get('cycle', ''))} / {h(item.get('phase', ''))} / {h(item.get('iteration', ''))}</td>
<td>{h(item.get('purpose', ''))}</td><td>{number(item.get('metrics', {}).get(state['metric']))}</td>
<td>{number(item.get('objective_loss'))}</td><td>{h(item.get('opponent_file') or str(item.get('opponent_revision', ''))[:12])}</td></tr>'''
            for item in record.get("evaluations", []))
        body = f'''<p>{link(page, main_page, '← Run report')}</p><h1>{h(row['candidate_file'])}</h1>
<p><span class="badge {h(row['status'])}">{h(badge)}</span> {selected}</p>
<section><h2>Decision and origin</h2><p>{h(row['reason'] or 'Initial implementation; no selection comparison.')}</p>
<p>Parent: <code>{h(row['parent_file'] or 'None (baseline)')}</code><br>Frozen opponent: <code>{h(row['opponent_file'] or 'See evaluation history')}</code><br>
Cycle {row['cycle']}, iteration {row['iteration']}, attempt {row['attempt']}. Created {h(local_time(row['at']))}.</p>
<p>Agent rationale: {h(record.get('rationale') or 'No rationale supplied.')}</p>
<p>Attempt duration: {number(row['elapsed_seconds'])} seconds.</p>
<p>{link(page, change['path'], 'Open Python source')}</p></section>
<section><h2>Score comparison</h2><p>{h(metric_note(state['metric']))}</p>
<table><tr><th>Value</th><th>Incumbent</th><th>Candidate</th></tr>
<tr><td>{h(state['metric'])}</td><td>{number(row['incumbent_metric'])}</td><td>{number(row['candidate_metric'])}</td></tr>
<tr><td>Selection loss (lower is better)</td><td>{number(row['incumbent_loss'])}</td><td>{number(row['candidate_loss'])}</td></tr></table></section>
<section><h2>Code changes from parent</h2><p>{change['added']} lines added; {change['removed']} removed.
{'Source is identical to the parent.' if not change['diff'] else ''}</p><pre>{'<br>'.join(colored) if colored else 'No code changes.'}</pre>
<details><summary>Full implementation</summary><pre>{h(change['source'])}</pre></details></section>
<section><h2>Evaluation history</h2><p class="note">A frozen version can be evaluated against many opponents. Its latest score may involve an opponent that was not selected.</p>
<div class="scroll"><table><tr><th>Cycle / phase / step</th><th>Purpose</th><th>{h(state['metric'])}</th><th>Selection loss</th><th>Opponent</th></tr>
{evaluation_rows or '<tr><td colspan="5">No successful evaluation recorded.</td></tr>'}</table></div></section>'''
        page.write_text(document(row["candidate_file"], body))

    selected_cards = []
    for role, history in histories.items():
        current = history.get("current")
        record = history.get("implementations", {}).get(current)
        if not record:
            selected_cards.append(f'<div class="card"><h2>{h(role.title())}</h2><p>No selected implementation.</p></div>')
            continue
        lineage, cursor, seen = [], current, set()
        while cursor and cursor not in seen and cursor in history["implementations"]:
            seen.add(cursor)
            lineage.append(link(main_page, pages[role, cursor], history["implementations"][cursor]["file"]))
            cursor = history["implementations"][cursor].get("parent")
        selected_cards.append(f'''<div class="card"><h2>{h(role.title())}</h2>
<p>{link(main_page, source_path(root, run_id, role, record), record['file'])}</p>
<p class="muted">Selected lineage</p><p class="lineage">{' → '.join(reversed(lineage))}</p></div>''')

    pair_rows = []
    for item in state.get("evaluations", []):
        pair = item.get("pair", {})
        selected_pair = all(pair.get(role) == histories[role].get("current") for role in ROLES)
        pair_rows.append(f'''<tr><td>{h(item.get('cycle', ''))} / {h(item.get('phase', ''))} / {h(item.get('iteration', ''))}</td>
<td>{h(item.get('purpose', ''))}</td><td>{h(pair.get('discriminator', ''))}</td><td>{h(pair.get('generator', ''))}</td>
<td>{number(item.get('metrics', {}).get(state['metric']))}</td><td>{'Current selected pair' if selected_pair else ''}</td></tr>''')
    counts = {status: sum(row["status"] == status for row in rows) for status in ("accepted", "rejected", "failed", "evaluation_failed")}
    total_failures = counts["failed"] + counts["evaluation_failed"]
    selected_score = selected_pair_score(state, histories)
    datasets = "".join(f'<tr><td>{h(name)}</td><td>{h(shape)}</td></tr>' for name, shape in state.get("datasets", {}).items())
    error = f'<p class="note">Run error: {h(state["error"])}</p>' if state.get("error") else ""
    note = f'<p class="note">{h(state["report_note"])}</p>' if state.get("report_note") else ""
    body = f'''<p class="muted">ADVERSARIAL SCIENCE · DEALER</p><h1>Implementation evolution</h1>
<p>Run <code>{h(run_id)}</code> · <strong>{h(state.get('status', 'unknown').upper())}</strong><br>
Started {h(local_time(state.get('created_at')))} · Finished {h(local_time(state.get('finished_at')))}</p>{error}{note}
<div class="cards"><div class="card"><div class="value">{counts['accepted']}</div>Accepted improvements</div>
<div class="card"><div class="value">{counts['rejected']}</div>Valid candidates not selected</div>
<div class="card"><div class="value">{total_failures}</div>Failed attempts</div>
<div class="card"><div class="value" id="selected-pair-score">{number(selected_score)}</div>
Latest {h(state['metric'])} of the selected D + G pair</div></div>
<section><h2>How to read this report</h2><p>{h(metric_note(state['metric']))}</p><p>{h(DECISION_EXPLANATION)}</p>
<p class="note">Compare a candidate with its incumbent within the same phase: both face the same frozen opponent and batch seeds.
Scores across different phases describe different matchups and are not a single learning curve.</p>
<p>Filename example: <code>discriminator_v001_c001_i01_a01.py</code> means version 1, cycle 1, iteration 1, attempt 1.
Version 0 is the baseline. Click a file below for its rationale, parent diff, and scores.</p>
<p>{link(main_page, folder / 'metrics.csv', 'Download decision metrics (CSV)')} · {link(main_page, folder / 'state.json', 'Dealer state (JSON)')}</p></section>
<div class="cards">{''.join(selected_cards)}</div>
<section><h2>Submission timeline</h2><div class="filters"><input id="search" type="search" placeholder="Search files, decisions, or reasons" aria-label="Search timeline">
<select id="role" aria-label="Agent"><option value="">Both agents</option value="discriminator">Discriminator</option><option value="generator">Generator</option></select>
<select id="status" aria-label="Decision"><option value="">All decisions</option><option value="accepted">Accepted</option><option value="rejected">Not selected</option>
<option value="failed">Failed before publication</option><option value="evaluation_failed">Evaluation failed</option><option value="baseline">Baseline</option></select></div>
<div class="scroll"><table><thead><tr><th>Implementation</th><th>Cycle / step / attempt</th><th>Parent / opponent</th>
<th>{h(state['metric'])}<br>incumbent → candidate</th><th>Selection loss<br>incumbent → candidate</th><th>Decision and reason</th><th>Code changes</th></tr></thead>
<tbody>{''.join(table_rows) or '<tr><td colspan="7">No submissions recorded yet.</td></tr>'}</tbody></table></div></section>
<section><h2>Pair evaluation chronology</h2><p>Each row identifies both implementations actually evaluated. Rejected opponents remain visible here.</p>
<div class="scroll"><table><tr><th>Cycle / phase / step</th><th>Purpose</th><th>D version</th><th>G version</th><th>{h(state['metric'])}</th><th>Pair status</th></tr>
{''.join(pair_rows) or '<tr><td colspan="6">This older run has no pair log; individual file reports show its recorded evaluations.</td></tr>'}</table></div></section>
<section><h2>Configuration and data</h2><pre>{h(json.dumps(state.get('config', {}), indent=2))}</pre>
<table><tr><th>Dataset</th><th>Shape</th></tr>{datasets}</table></section>'''
    main_page.write_text(document(f"Dealer run {run_id}", body))
    fields = ["role", "candidate_file", "cycle", "iteration", "attempt", "status", "current", "parent_file", "opponent_file",
              "metric_name", "incumbent_metric", "candidate_metric", "incumbent_loss", "candidate_loss", "loss_change", "reason", "stage", "elapsed_seconds", "at"]
    with (folder / "metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    return main_page


def regenerate_reports(root: Path, run_id: str) -> Path:
    """Read an existing run without Docker, API calls, or changing source/metadata."""
    if not re.fullmatch(r"[A-Za-z0-9_-]+", run_id):
        raise ValueError("Use a run ID from the runs/ directory")
    root = Path(root).resolve()
    state = json.loads((root / "runs" / run_id / "state.json").read_text())
    if state.get("run_id") != run_id:
        raise ValueError("Run ID does not match state.json")
    histories = {role: json.loads((root / "agents" / role / "history" / run_id / "metadata.json").read_text()) for role in ROLES}
    return write_reports(root, state, histories)
