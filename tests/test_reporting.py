"""Exercise human-facing decisions and reports with trusted, local test fixtures."""

import contextlib
import csv
import hashlib
from html.parser import HTMLParser
import io
import json
from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch
from urllib.parse import unquote

import numpy as np

import Dealer as dealer_module
from Dealer import BASELINES, Config, Dealer
from agent_support.reporting import number, regenerate_reports, selected_pair_score
from agent_support.submission_tool import Submission, submit_python
from test_dealer import BAD_G, GOOD_D, GOOD_G, FixtureAgent, FixtureSandbox, ROOT


class Links(HTMLParser):
    def __init__(self):
        super().__init__()
        self.links = []
        self.external_assets = []
    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])
        if tag in ("script", "img", "link") and ("src" in attrs or "href" in attrs):
            self.external_assets.append(attrs.get("src", attrs.get("href")))


class ReportingTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)

    def make_dealer(self, bodies=None, *, n=2, retries=1, metric=None, agent=None):
        bodies = bodies or {"discriminator": [GOOD_D, BASELINES["discriminator"]], "generator": [GOOD_G, BAD_G]}
        self.agent = agent or FixtureAgent(bodies)
        return Dealer(Config(cycles=1, n=n, retries=retries), {"fixture": np.full((24, 100, 2), 4.0)},
                      root=self.root, agent=self.agent, sandbox=FixtureSandbox(), metric=metric)

    def run_dealer(self, dealer):
        output = io.StringIO()
        with contextlib.redirect_stdout(output):
            dealer.run()
        return output.getvalue()

    def csv_rows(self, dealer):
        with (dealer.private_path / "metrics.csv").open() as stream:
            return list(csv.DictReader(stream))

    def test_readable_names_and_terminal_decision_explanations(self):
        dealer = self.make_dealer()
        output = self.run_dealer(dealer)
        for role, history in dealer.histories.items():
            self.assertEqual([item["file"] for item in history.data["implementations"].values()], [
                f"{role}_v000_baseline.py", f"{role}_v001_c001_i01_a01.py", f"{role}_v002_c001_i02_a01.py",
            ])
        for explanation in ("NOT SELECTED (valid candidate)", "Selection loss increased", "ACCEPTED",
                            "not an accuracy percentage", "negative G loss is expected", "Frozen generator",
                            "incumbent", "candidate", "Selected discriminator", "Report:"):
            self.assertIn(explanation.lower(), output.lower())
        self.assertEqual((dealer.private_path / "terminal.log").read_text(), output)
        record = dealer.histories["generator"].data["implementations"]["generator_v002_c001_i02_a01"]
        self.assertGreater(record["comparison"]["loss_change"], 0)
        self.assertIn("keeping generator_v001", record["decision_reason"])

    def test_tied_valid_source_has_a_clear_reason_and_keeps_the_incumbent(self):
        dealer = self.make_dealer({"discriminator": [], "generator": []}, n=1)
        output = self.run_dealer(dealer)
        self.assertIn("Selection loss tied; keeping", output)
        self.assertIn("Source is identical to the incumbent", output)
        rows = [row for row in self.csv_rows(dealer) if row["status"] == "rejected"]
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(float(row["loss_change"]) == 0 for row in rows))

    def test_reports_show_lineage_diffs_and_exact_before_after_scores(self):
        dealer = self.make_dealer()
        self.run_dealer(dealer)
        main = (dealer.private_path / "report.html").read_text()
        self.assertIn("Selected lineage", main)
        self.assertIn("different matchups", main)
        self.assertIn("binary_cross_entropy", main)
        rows = self.csv_rows(dealer)
        self.assertEqual(len(rows), 6)
        self.assertEqual(sum(row["status"] == "accepted" for row in rows), 2)
        self.assertEqual(sum(row["status"] == "rejected" for row in rows), 2)
        self.assertEqual(sum(row["current"] == "True" for row in rows), 2)
        for row in rows:
            if row["status"] not in ("accepted", "rejected"):
                continue
            key = Path(row["candidate_file"]).stem
            record = dealer.histories[row["role"]].data["implementations"][key]
            self.assertEqual(float(row["incumbent_loss"]), record["comparison"]["incumbent_loss"])
            self.assertEqual(float(row["candidate_loss"]), record["comparison"]["candidate_loss"])
            detail = (dealer.private_path / "reports" / row["role"] / f"{key}.html").read_text()
            self.assertIn("Code changes from parent", detail)
            self.assertIn(row["parent_file"], detail)
            self.assertIn("Agent rationale: Trusted test fixture", detail)
            self.assertIn("@@", detail)
        self.assertFalse(any((self.root / "agents").rglob("*.html")))

    def test_all_report_links_resolve_and_pages_work_without_external_assets(self):
        dealer = self.make_dealer()
        self.run_dealer(dealer)
        pages = list(dealer.private_path.rglob("*.html"))
        self.assertEqual(len(pages), 7)
        for page in pages:
            parser = Links()
            parser.feed(page.read_text())
            self.assertFalse(parser.external_assets)
            for href in parser.links:
                target = (page.parent / unquote(href)).resolve()
                self.assertTrue(target.is_file(), f"Broken report link: {page} → {href}")

    def test_selected_pair_score_does_not_use_last_rejected_opponent(self):
        dealer = self.make_dealer()
        self.run_dealer(dealer)
        histories = {role: history.data for role, history in dealer.histories.items()}
        current = {role: history["current"] for role, history in histories.items()}
        self.assertNotEqual(dealer.state["evaluations"][-1]["pair"], current)
        expected = next(item["metrics"][dealer.metric.name] for item in reversed(dealer.state["evaluations"])
                        if item["pair"] == current)
        self.assertEqual(selected_pair_score(dealer.state, histories), expected)
        html = (dealer.private_path / "report.html").read_text()
        self.assertEqual(re.search(r'id="selected-pair-score">([^<]+)', html).group(1), number(expected))

    def test_retries_name_attempts_and_do_not_invent_metrics_for_invalid_files(self):
        dealer = self.make_dealer({"discriminator": ["return (", GOOD_D], "generator": [GOOD_G]}, n=1)
        output = self.run_dealer(dealer)
        self.assertIn("FAILED during validation", output)
        self.assertIn("retrying this iteration", output)
        rows = self.csv_rows(dealer)
        failure = next(row for row in rows if row["status"] == "failed")
        self.assertEqual(failure["candidate_file"], "discriminator_v001_c001_i01_a01.py")
        self.assertEqual(failure["candidate_metric"], "")
        self.assertEqual(failure["candidate_loss"], "")
        good = next(row for row in rows if row["candidate_file"] == "discriminator_v001_c001_i01_a02.py")
        self.assertEqual(good["status"], "accepted")
        self.assertFalse((dealer.histories["discriminator"].path / failure["candidate_file"]).exists())
        self.assertIn(failure["candidate_file"], (dealer.private_path / "report.html").read_text())

    def test_file_reports_are_written_for_evaluation_failures(self):
        bad = "if len(values) > 17:\n    raise ValueError('EXPLICIT_RUNTIME_FAILURE')\nreturn np.full(len(values), 0.5)"
        dealer = self.make_dealer({"discriminator": [bad, GOOD_D], "generator": [GOOD_G]}, n=1)
        self.run_dealer(dealer)
        failure = next(row for row in self.csv_rows(dealer) if row["status"] == "evaluation_failed")
        key = Path(failure["candidate_file"]).stem
        detail = dealer.private_path / "reports" / "discriminator" / f"{key}.html"
        self.assertIn("EXPLICIT_RUNTIME_FAILURE", detail.read_text())
        self.assertIn("No successful evaluation recorded", detail.read_text())
        self.assertEqual(failure["candidate_loss"], "")

    def test_reports_survive_interruption_and_baseline_failure(self):
        class InterruptedAgent:
            def request(self, role, request):
                raise KeyboardInterrupt("Fixture interrupted")
        dealer = self.make_dealer(agent=InterruptedAgent())
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(KeyboardInterrupt):
            dealer.run()
        self.assertEqual(dealer.state["status"], "interrupted")
        self.assertIn("INTERRUPTED", (dealer.private_path / "report.html").read_text())
        self.assertTrue((dealer.private_path / "metrics.csv").is_file())
        failed = self.make_dealer()
        with patch.object(failed.sandbox, "validate", side_effect=RuntimeError("Fixture baseline failure")), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(RuntimeError):
            failed.run()
        self.assertEqual(failed.state["status"], "failed")
        self.assertIn("Fixture baseline failure", (failed.private_path / "report.html").read_text())

    def test_custom_metric_report_does_not_claim_bce_specific_meaning(self):
        class CustomMetric:
            name = "custom_metric"
            def evaluate(self, labels, probabilities):
                return float(np.mean((labels - probabilities) ** 2))
            def objective(self, role, score):
                return score if role == "discriminator" else -score
        dealer = self.make_dealer(metric=CustomMetric())
        self.run_dealer(dealer)
        report = (dealer.private_path / "report.html").read_text()
        self.assertIn("custom_metric", report)
        self.assertIn("No BCE-specific direction or chance value is assumed", report)
        self.assertNotIn("negative BCE for G", report)

    def test_final_report_failure_is_not_reported_as_success(self):
        dealer = self.make_dealer(n=1)
        original = dealer.update_reports
        def render_until_finalization():
            if dealer.state.get("finished_at"):
                raise OSError("Fixture final report failure")
            return original()
        with patch.object(dealer, "update_reports", side_effect=render_until_finalization), \
             contextlib.redirect_stdout(io.StringIO()), self.assertRaises(OSError):
            dealer.run()
        state = json.loads((dealer.private_path / "state.json").read_text())
        self.assertEqual(state["status"], "report_failed")
        self.assertIn("Fixture final report failure", state["report_error"])

    def test_regeneration_preserves_existing_artifacts_and_metadata(self):
        dealer = self.make_dealer()
        self.run_dealer(dealer)
        originals = {path: path.read_bytes() for path in [dealer.private_path / "state.json",
            *(self.root / "agents").rglob("*.py"), *(self.root / "agents").rglob("metadata.json")]}
        with patch.object(dealer_module, "ROOT", self.root), patch.object(dealer_module, "preflight") as preflight, \
             contextlib.redirect_stdout(io.StringIO()):
            dealer_module.main(["--report-run", dealer.run_id])
            preflight.assert_not_called()
        self.assertTrue((dealer.private_path / "report.html").is_file())
        for path, content in originals.items():
            self.assertEqual(path.read_bytes(), content)

    def test_legacy_random_names_are_reported_without_executing_or_renaming_source(self):
        run_id = "legacy_run"
        folder = self.root / "runs" / run_id
        folder.mkdir(parents=True)
        state = {"run_id": run_id, "metric": "binary_cross_entropy", "status": "complete", "config": {}, "events": []}
        (folder / "state.json").write_text(json.dumps(state))
        for role in ("discriminator", "generator"):
            history = self.root / "agents" / role / "history" / run_id
            history.mkdir(parents=True)
            key = role + "_Abc_123"
            source = "raise RuntimeError('REPORT_MUST_NEVER_EXECUTE_SOURCE')\n"
            (history / f"{key}.py").write_text(source)
            metadata = {"role": role, "current": key, "implementations": {key: {
                "file": f"{key}.py", "parent": None, "status": "baseline", "sha256": hashlib.sha256(source.encode()).hexdigest(),
                "rationale": "<script>alert('unsafe')</script>", "evaluations": [],
            }}, "failures": []}
            (history / "metadata.json").write_text(json.dumps(metadata))
        page = regenerate_reports(self.root, run_id)
        self.assertTrue(page.is_file())
        detail = (folder / "reports" / "generator" / "generator_Abc_123.html").read_text()
        self.assertIn("&lt;script&gt;", detail)
        self.assertNotIn("<script>alert", detail)
        self.assertTrue((self.root / "agents/generator/history" / run_id / "generator_Abc_123.py").exists())

    def test_submission_filenames_cannot_overwrite_or_escape_the_history(self):
        arguments = Submission(kind="generator", body=BASELINES["generator"]).model_dump_json()
        directory = self.root / "submissions"
        kwargs = {"template_dir": ROOT / "agents/generator", "validator": FixtureSandbox().validate}
        first = submit_python(arguments, directory, filename="generator_v000_baseline.py", **kwargs)
        self.assertTrue(first["ok"])
        original = Path(first["path"]).read_bytes()
        second = submit_python(arguments, directory, filename="generator_v000_baseline.py", **kwargs)
        self.assertFalse(second["ok"])
        self.assertEqual(Path(first["path"]).read_bytes(), original)
        for filename in ("../escape.py", "discriminator_bad.py", "/tmp/generator_bad.py"):
            self.assertFalse(submit_python(arguments, directory, filename=filename, **kwargs)["ok"])
        sequential = submit_python(arguments, directory, **kwargs)
        self.assertEqual(Path(sequential["path"]).name, "generator_v000.py")


if __name__ == "__main__":
    unittest.main()
