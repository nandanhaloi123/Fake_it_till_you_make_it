"""Alternate discriminator and generator improvement while keeping the opponent frozen.

Run with --help. Real data stays on the Dealer host. Agents receive only their
own source history and scalar scores; candidate code executes only in Docker.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import importlib
import json
import math
import os
from pathlib import Path
import secrets
import shlex
import shutil
import subprocess
import tempfile
import time
from typing import Protocol
import uuid

import numpy as np

from agents.discriminator.tool_discriminator import submit_discriminator
from agents.generator.tool_generator import submit_generator
from agent_support.reporting import DECISION_EXPLANATION, metric_note, regenerate_reports, write_reports


ROOT = Path(__file__).resolve().parent
ROLES = ("discriminator", "generator")
SUBMITTERS = {"generator": submit_generator, "discriminator": submit_discriminator}
BASELINES = {
    "generator": "return Outputs(total=np.random.default_rng(inputs.seed).normal(size=(inputs.n, 100, 2)))",
    "discriminator": "return np.full(values.shape[0], 0.5, dtype=np.float64)",
}


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    """Publish a complete manifest, including when a run is interrupted."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


class Metric(Protocol):
    """Supply another metric to Dealer(metric=...) or --metric module:factory."""

    name: str

    def evaluate(self, labels: np.ndarray, probabilities: np.ndarray) -> float: ...

    def objective(self, role: str, score: float) -> float:
        """Convert the metric to an objective that this role minimizes."""
        ...


class BinaryCrossEntropy:
    name = "binary_cross_entropy"

    def evaluate(self, labels: np.ndarray, probabilities: np.ndarray) -> float:
        p = np.clip(probabilities, 1e-12, 1 - 1e-12)
        return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log1p(-p)))

    def objective(self, role: str, score: float) -> float:
        # A minimax objective: D lowers its classification loss; G raises it.
        return score if role == "discriminator" else -score


@dataclass
class Config:
    cycles: int
    n: int = 2
    retries: int = 5
    seed: int = 0
    script_timeout: float = 30
    agent_timeout: float = 180
    sandbox_image: str = "adversarial-science-sandbox:latest"
    agent_command: tuple[str, ...] = ("python", "-m", "agent_support.agent_runner")
    generator_container: str = "agent-generator"
    discriminator_container: str = "agent-discriminator"
    memory: str = "512m"
    cpus: float = 1

    def __post_init__(self):
        if self.cycles < 1 or self.n < 1 or self.retries < 0 or self.seed < 0:
            raise ValueError("cycles/n must be positive; retries/seed must be nonnegative")
        if self.script_timeout <= 0 or self.agent_timeout <= 0 or self.cpus <= 0:
            raise ValueError("Timeouts and CPU limit must be positive")
        if not self.agent_command:
            raise ValueError("agent_command must not be empty")


class ExecutionError(RuntimeError):
    def __init__(self, role: str, message: str):
        self.role = role
        super().__init__(message)


class DockerSandbox:
    """Mount one source file and its inputs, never a history directory or secrets."""

    def __init__(self, config: Config):
        self.config = config

    def _run(self, source: Path, role: str, operation: str, *, n=0, seed=0, values=None):
        name = f"dealer-sandbox-{uuid.uuid4().hex}"
        with tempfile.TemporaryDirectory(prefix="dealer-sandbox-") as temporary:
            stage = Path(temporary)
            candidate = stage / "candidate.py"
            shutil.copyfile(source, candidate)
            output = stage / "output"
            output.mkdir()
            result = output / ("validated.txt" if operation == "validate" else "result.npy")
            command = [
                "docker", "run", "--rm", "--name", name,
                "--network", "none", "--read-only", "--cap-drop", "ALL",
                "--security-opt", "no-new-privileges", "--pids-limit", "64",
                "--memory", self.config.memory, "--cpus", str(self.config.cpus),
                "--user", f"{os.getuid()}:{os.getgid()}",
                "--tmpfs", "/tmp:rw,noexec,nosuid,size=64m",
                "--env", "OPENBLAS_NUM_THREADS=1", "--env", "OMP_NUM_THREADS=1",
                "--mount", f"type=bind,source={candidate},target=/candidate.py,readonly",
                "--mount", f"type=bind,source={output},target=/output",
            ]
            if values is not None:
                input_file = stage / "input.npy"
                np.save(input_file, values, allow_pickle=False)
                command += ["--mount", f"type=bind,source={input_file},target=/input.npy,readonly"]
            command += [
                self.config.sandbox_image, operation,
                "--source", "/candidate.py", "--kind", role,
                "--output", f"/output/{result.name}",
                "--n", str(n), "--seed", str(seed),
            ]
            if values is not None:
                command += ["--input", "/input.npy"]
            try:
                process = subprocess.run(command, capture_output=True, text=True,
                                         timeout=self.config.script_timeout)
                if process.returncode:
                    raise ExecutionError(role, process.stderr[-2000:] or "Sandbox execution failed")
            except subprocess.TimeoutExpired as error:
                raise ExecutionError(role, "Sandbox execution exceeded its timeout") from error
            finally:
                # Killing docker's client does not kill its container. Remove it explicitly.
                subprocess.run(["docker", "rm", "--force", name],
                               capture_output=True, timeout=10)
            if not result.is_file() or result.is_symlink():
                raise ExecutionError(role, "Sandbox did not produce the required output")
            if operation == "validate":
                if result.stat().st_size != len("validated\n") or result.read_text() != "validated\n":
                    raise ExecutionError(role, "Runtime validation did not complete")
                return None
            expected = (n, 100, 2) if role == "generator" else (len(values),)
            if result.stat().st_size > math.prod(expected) * 8 + 4096:
                raise ExecutionError(role, "Sandbox output exceeds the expected array size")
            try:
                # Check the header before NumPy can allocate from untrusted dimensions.
                with result.open("rb") as stream:
                    version = np.lib.format.read_magic(stream)
                    if version == (1, 0):
                        shape, _, dtype = np.lib.format.read_array_header_1_0(stream)
                    elif version == (2, 0):
                        shape, _, dtype = np.lib.format.read_array_header_2_0(stream)
                    else:
                        raise ValueError("Unsupported NumPy output format")
                    if shape != expected or dtype != np.dtype("float64"):
                        raise ValueError("Unexpected output dimensions or dtype")
                    if result.stat().st_size != stream.tell() + math.prod(expected) * dtype.itemsize:
                        raise ValueError("Unexpected output payload size")
                array = np.load(result, allow_pickle=False)
            except (ValueError, OSError) as error:
                raise ExecutionError(role, "Sandbox output is not a valid NumPy array") from error
            if array.shape != expected or not np.all(np.isfinite(array)):
                raise ExecutionError(role, f"Expected finite output with shape {expected}")
            if role == "discriminator" and np.any((array < 0) | (array > 1)):
                raise ExecutionError(role, "Discriminator probabilities must be in [0, 1]")
            return array

    def validate(self, source: Path, role: str) -> None:
        self._run(source, role, "validate")

    def generate(self, source: Path, n: int, seed: int) -> np.ndarray:
        return self._run(source, "generator", "generate", n=n, seed=seed)

    def discriminate(self, source: Path, values: np.ndarray) -> np.ndarray:
        return self._run(source, "discriminator", "discriminate", values=values)


class DockerAgent:
    """Custom commands may replace the runner, using the same JSON protocol."""

    def __init__(self, config: Config):
        self.config = config

    def request(self, role: str, request: dict) -> dict:
        container = getattr(self.config, f"{role}_container")
        try:
            process = subprocess.run(
                ["docker", "exec", "-i", container,
                 "python", "-m", "agent_support.command_runner", "--timeout",
                 str(self.config.agent_timeout), *self.config.agent_command],
                input=json.dumps(request), capture_output=True, text=True,
                timeout=self.config.agent_timeout + 10,
            )
        except subprocess.TimeoutExpired as error:
            raise RuntimeError("Agent request exceeded its timeout") from error
        if process.returncode:
            raise RuntimeError(process.stderr[-2000:] or "Agent command failed")
        try:
            response = json.loads(process.stdout)
            if response["tool_name"] != f"submit_{role}" or not isinstance(response["arguments"], str):
                raise ValueError("Response must call this agent's submission tool")
            if not isinstance(response.get("rationale", ""), str):
                raise ValueError("Rationale must be a string")
            return response
        except (ValueError, KeyError, TypeError) as error:
            raise RuntimeError(f"Invalid agent response: {error}") from error


class History:
    def __init__(self, path: Path, role: str, run_id: str, metric_name: str):
        path.mkdir(parents=True, exist_ok=False)
        self.path = path
        self.data = {
            "schema_version": 2, "run_id": run_id, "role": role,
            "metric": metric_name, "objective": "minimize objective_loss",
            "sample_shape": [100, 2], "current": None, "implementations": {}, "failures": [],
        }
        self.save()

    def save(self):
        write_json(self.path / "metadata.json", self.data)

    def next_filename(self, cycle: int, iteration: int, attempt: int) -> str:
        role = self.data["role"]
        version = len(self.data["implementations"])
        if cycle == 0:
            return f"{role}_v000_baseline.py"
        return f"{role}_v{version:03d}_c{cycle:03d}_i{iteration:02d}_a{attempt + 1:02d}.py"

    def add(self, path: Path, *, rationale: str, context: dict) -> str:
        key = path.stem
        self.data["implementations"][key] = {
            "version": len(self.data["implementations"]),
            "file": path.name, "sha256": digest(path), "created_at": now(),
            "parent": self.data["current"], "rationale": rationale,
            "status": "validated", **context, "evaluations": [],
        }
        self.save()
        return key

    def source(self, key: str) -> Path:
        record = self.data["implementations"][key]
        path = self.path / record["file"]
        if digest(path) != record["sha256"]:
            raise RuntimeError(f"Recorded {self.data['role']} implementation was modified: {key}")
        return path

    def status(self, key: str, status: str, *, promote=False):
        self.data["implementations"][key]["status"] = status
        if promote:
            self.data["current"] = key
        self.save()

    def failure(self, context: dict, error: str, key: str | None = None):
        self.data["failures"].append({**context, "at": now(), "implementation": key, "error": error})
        if key:
            self.data["implementations"][key]["status"] = "evaluation_failed"
        self.save()


class Dealer:
    def __init__(
        self, config: Config, datasets: dict[str, np.ndarray], *,
        root: Path = ROOT, metric: Metric | None = None,
        sandbox=None, agent=None,
    ):
        self.config = config
        self.datasets = validate_datasets(datasets)
        self.metric = metric or BinaryCrossEntropy()
        self.sandbox = sandbox or DockerSandbox(config)
        self.agent = agent or DockerAgent(config)
        # A public experiment/generator seed must not reveal the batch labels.
        # Keep this salt only in Dealer's private state so batches can be replayed.
        self.shuffle_secret = secrets.randbits(128)
        self.run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ-") + uuid.uuid4().hex[:8]
        self.root = Path(root).resolve()
        self.private_path = self.root / "runs" / self.run_id
        self.histories = {
            role: History(self.root / "agents" / role / "history" / self.run_id,
                          role, self.run_id, self.metric.name)
            for role in ROLES
        }
        self.state = {
            "run_id": self.run_id, "created_at": now(), "status": "initialized",
            "config": vars(config), "metric": self.metric.name,
            "shuffle_secret": self.shuffle_secret,
            "datasets": {name: list(array.shape) for name, array in self.datasets.items()},
            "events": [], "evaluations": [], "current": {},
        }
        self.save()

    def save(self):
        self.state["current"] = {role: history.data["current"] for role, history in self.histories.items()}
        write_json(self.private_path / "state.json", self.state)

    def log(self, message: str):
        print(message, flush=True)
        with (self.private_path / "terminal.log").open("a") as stream:
            stream.write(message + "\n")

    def update_reports(self):
        return write_reports(self.root, self.state, {role: history.data for role, history in self.histories.items()})

    def initialize(self):
        self.log("\nCreating and validating the starting implementations...")
        for role in ROLES:
            history = self.histories[role]
            filename = history.next_filename(0, 0, 0)
            self.log(f"  {role.title()}: {filename}")
            result = SUBMITTERS[role](json.dumps({"body": BASELINES[role]}), history.path,
                                      validator=self.sandbox.validate, filename=filename)
            if not result["ok"]:
                failure_context = {"cycle": 0, "phase": role, "iteration": 0, "attempt": 0,
                                   "stage": "validation", "candidate_file": filename}
                history.failure(failure_context, result["error"])
                self.state["events"].append({**failure_context, "implementation": None, "error": result["error"]})
                raise RuntimeError(f"Cannot validate the {role} baseline: {result['error']}")
            rationale = ("Always predicts 0.5: random-chance discrimination."
                         if role == "discriminator" else "Draws 100 independent standard-normal 2D points per sample using the supplied seed.")
            key = history.add(Path(result["path"]), rationale=rationale,
                              context={"cycle": 0, "iteration": 0, "attempt": 0})
            history.status(key, "baseline", promote=True)
        self.save()
        self.update_reports()

    def evaluate(self, pair: dict[str, str], seed: int, context: dict) -> dict:
        sources = {role: self.histories[role].source(key) for role, key in pair.items()}
        total, count = 0.0, 0
        for index, real in enumerate(self.datasets.values()):
            data_seed = int(np.random.SeedSequence([seed, index]).generate_state(1)[0])
            self.log(f"    Dataset {index + 1}/{len(self.datasets)}: running G to generate {len(real)} fake samples...")
            fake = self.sandbox.generate(sources["generator"], len(real), data_seed)
            # Mix whole 100-point samples along the batch axis; never flatten points.
            values = np.concatenate((real, fake), axis=0)
            labels = np.concatenate((np.zeros(len(real)), np.ones(len(fake))))
            shuffle_rng = np.random.default_rng(np.random.SeedSequence([self.shuffle_secret, seed, index]))
            order = shuffle_rng.permutation(len(values))
            # Only coordinates cross the sandbox boundary; Dealer retains labels.
            self.log(f"    Running D on {len(values)} shuffled samples ({len(real)} real + {len(fake)} fake)...")
            probabilities = self.sandbox.discriminate(sources["discriminator"], values[order])
            score = float(self.metric.evaluate(labels[order], probabilities))
            if not math.isfinite(score):
                raise ValueError("Metric returned a nonfinite score")
            total += score * len(values)
            count += len(values)
        score = total / count
        objectives = {role: float(self.metric.objective(role, score)) for role in ROLES}
        if not all(math.isfinite(value) for value in objectives.values()):
            raise ValueError("Metric returned a nonfinite objective")
        for role in ROLES:
            opponent = "generator" if role == "discriminator" else "discriminator"
            history = self.histories[role]
            history.data["implementations"][pair[role]]["evaluations"].append({
                **context, "at": now(),
                "opponent_revision": self.histories[opponent].data["implementations"][pair[opponent]]["sha256"],
                "opponent_file": sources[opponent].name,
                "metrics": {self.metric.name: score}, "objective_loss": objectives[role],
            })
            history.save()
        evaluation = {"metrics": {self.metric.name: score}, "objectives": objectives}
        self.state["evaluations"].append({**context, "at": now(), "pair": dict(pair),
                                          "seed": seed, "sample_count": count, **evaluation})
        self.save()
        return evaluation

    def improve(self, role: str, cycle: int):
        seed = int(np.random.SeedSequence([self.config.seed, cycle, ROLES.index(role)]).generate_state(1)[0])
        context = {"cycle": cycle, "phase": role, "iteration": 0}
        pair = {kind: history.data["current"] for kind, history in self.histories.items()}
        history = self.histories[role]
        opponent = "generator" if role == "discriminator" else "discriminator"
        frozen = pair[opponent]
        opponent_file = self.histories[opponent].data["implementations"][frozen]["file"]
        incumbent_file = history.data["implementations"][pair[role]]["file"]
        self.log(f"\nCycle {cycle}/{self.config.cycles} — improve {role.title()} ({self.config.n} iterations)")
        self.log(f"  Frozen {opponent}: {opponent_file}")
        self.log(f"  Active {role}: {incumbent_file}")
        self.log("  Evaluating the incumbent for a fair comparison in this phase...")
        best = self.evaluate(pair, seed, {**context, "purpose": "phase_baseline"})
        self.log(f"  Phase baseline: {self.metric.name}={best['metrics'][self.metric.name]:.10g}; "
                 f"{role} selection loss={best['objectives'][role]:.10g} (lower is better).")
        self.update_reports()
        for iteration in range(1, self.config.n + 1):
            previous_attempt = None
            for attempt in range(self.config.retries + 1):
                context = {"cycle": cycle, "phase": role, "iteration": iteration, "attempt": attempt}
                key = None
                response = None
                filename = history.next_filename(cycle, iteration, attempt)
                incumbent_file = history.data["implementations"][pair[role]]["file"]
                stage = "generation"
                started = time.monotonic()
                self.log(f"\n  {role.title()} iteration {iteration}/{self.config.n}, "
                         f"attempt {attempt + 1}/{self.config.retries + 1}")
                self.log(f"    Candidate: {filename}; parent: {incumbent_file}")
                try:
                    if self.histories[opponent].data["current"] != frozen:
                        raise RuntimeError("Frozen opponent changed during the phase")
                    # Check both incumbent files before asking the active agent for a revision.
                    for kind in ROLES:
                        self.histories[kind].source(pair[kind])
                    self.log("    Requesting an implementation from the model...")
                    response = self.agent.request(role, {
                        "role": role, "history_dir": f"history/{self.run_id}",
                        **context, "api_timeout": self.config.agent_timeout * 0.9,
                        "previous_attempt": previous_attempt,
                    })
                    stage = "validation"
                    self.log("    Validating syntax, output contract, and determinism in an offline container...")
                    result = SUBMITTERS[role](response["arguments"], history.path,
                                              validator=self.sandbox.validate, filename=filename)
                    if not result["ok"]:
                        raise RuntimeError(result["error"])
                    key = history.add(Path(result["path"]), rationale=response.get("rationale", ""), context=context)
                    candidate_pair = {**pair, role: key}
                    stage = "evaluation"
                    self.log(f"    Evaluating the validated candidate against frozen {opponent_file}...")
                    evaluation = self.evaluate(candidate_pair, seed, {**context, "purpose": "candidate"})
                except (RuntimeError, ValueError, OSError) as error:
                    # Opponent tracebacks may contain its source: never disclose them to this agent.
                    message = ("The frozen opponent could not evaluate this candidate"
                               if isinstance(error, ExecutionError) and error.role != role else str(error))
                    elapsed = time.monotonic() - started
                    failure_context = {**context, "stage": stage, "candidate_file": filename,
                                       "incumbent_file": incumbent_file, "opponent_file": opponent_file,
                                       "elapsed_seconds": elapsed}
                    history.failure(failure_context, message, key)
                    if key:
                        history.data["implementations"][key]["elapsed_seconds"] = elapsed
                        history.save()
                    previous_attempt = {"error": message,
                                        "arguments": response["arguments"] if response else None}
                    self.state["events"].append({**failure_context, "implementation": key, "error": str(error)})
                    self.save()
                    lines = [line.strip() for line in message.splitlines() if line.strip()
                             and not line.strip().startswith("For further information")]
                    self.log(f"    FAILED during {stage} after {elapsed:.1f}s: {(lines[-1] if lines else message)[:500]}")
                    if attempt < self.config.retries:
                        self.log(f"    Keeping {incumbent_file}; retrying this iteration. Full error is in the report.")
                    else:
                        self.log(f"    Retries exhausted. No candidate selected; keeping {incumbent_file} and advancing.")
                    self.update_reports()
                    continue

                # Reporting/selection errors are not candidate failures and must not trigger resubmission.
                before_loss, after_loss = best["objectives"][role], evaluation["objectives"][role]
                change = after_loss - before_loss
                accepted = change < 0
                reason = (f"Selection loss improved by {-change:.10g}; replaced {incumbent_file}." if accepted
                          else f"Selection loss tied; keeping {incumbent_file}." if change == 0
                          else f"Selection loss increased by {change:.10g}; keeping {incumbent_file}.")
                comparison = {
                    "incumbent": pair[role], "opponent_file": opponent_file,
                    "incumbent_metrics": dict(best["metrics"]), "candidate_metrics": dict(evaluation["metrics"]),
                    "incumbent_loss": before_loss, "candidate_loss": after_loss, "loss_change": change,
                }
                record = history.data["implementations"][key]
                record.update(comparison=comparison, decision_reason=reason, elapsed_seconds=time.monotonic() - started)
                if record["sha256"] == history.data["implementations"][pair[role]]["sha256"]:
                    reason += " Source is identical to the incumbent."
                    record["decision_reason"] = reason
                history.status(key, "accepted" if accepted else "rejected", promote=accepted)
                self.state["events"].append({**context, "implementation": key, "accepted": accepted,
                                             "evaluation": evaluation, "comparison": comparison, "reason": reason})
                self.log(f"    {self.metric.name}: incumbent {best['metrics'][self.metric.name]:.10g} "
                         f"→ candidate {evaluation['metrics'][self.metric.name]:.10g}")
                self.log(f"    Selection loss (lower is better): {before_loss:.10g} → {after_loss:.10g} "
                         f"(change {change:+.10g})")
                self.log(f"    {'ACCEPTED' if accepted else 'NOT SELECTED (valid candidate)'}: {reason}")
                if accepted:
                    pair, best = candidate_pair, evaluation
                self.save()
                self.update_reports()
                break

    def run(self) -> dict:
        self.state["status"] = "running"
        self.save()
        try:
            self.log(f"Dealer run: {self.run_id}")
            self.log(f"Plan: {self.config.cycles} cycles; {self.config.n} D iterations then "
                     f"{self.config.n} G iterations per cycle; up to {self.config.retries + 1} attempts per iteration.")
            self.log(f"Data: {len(self.datasets)} datasets, {sum(len(data) for data in self.datasets.values())} "
                     "real samples; 100 coordinate pairs per sample. Each evaluation mixes equal real/fake counts.")
            self.log(metric_note(self.metric.name))
            self.log(DECISION_EXPLANATION)
            self.log(f"Live report: {self.private_path / 'report.html'}")
            self.update_reports()
            self.initialize()
            for cycle in range(1, self.config.cycles + 1):
                for role in ROLES:
                    self.improve(role, cycle)
            self.state["status"] = "complete"
        except BaseException as error:
            self.state["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
            self.state["error"] = str(error)
            raise
        finally:
            self.state["finished_at"] = now()
            self.save()
            # Preserve a partial report on validation failures and Ctrl-C, too.
            try:
                self.update_reports()
            except (OSError, ValueError) as report_error:
                self.state["report_error"] = str(report_error)
                self.log(f"Report generation failed: {report_error}. Recorded state is in {self.private_path / 'state.json'}")
                if self.state["status"] == "complete":
                    self.state["status"] = "report_failed"
                    self.save()
                    raise
                self.save()
            accepted = sum(event.get("accepted") is True for event in self.state["events"])
            rejected = sum(event.get("accepted") is False for event in self.state["events"])
            failures = sum("error" in event for event in self.state["events"])
            self.log(f"\nRun {self.state['status'].upper()}: {accepted} improvements accepted, "
                     f"{rejected} valid candidates not selected, {failures} failed attempts.")
            for role, history in self.histories.items():
                if history.data["current"]:
                    record = history.data["implementations"][history.data["current"]]
                    self.log(f"  Selected {role}: {history.path / record['file']}")
            self.log(f"  Report: {self.private_path / 'report.html'}")
            self.log(f"  Decision metrics: {self.private_path / 'metrics.csv'}")
            self.log(f"  Terminal log: {self.private_path / 'terminal.log'}")
        return self.state


def validate_datasets(datasets: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    if not datasets:
        raise ValueError("Provide at least one evaluation dataset")
    validated = {}
    for name, values in datasets.items():
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 3 or array.shape[1:] != (100, 2) or not len(array) or not np.all(np.isfinite(array)):
            raise ValueError(f"Dataset {name!r} must be a nonempty finite array with shape (n, 100, 2)")
        validated[name] = array.copy()
    return validated


def load_datasets(paths: list[Path]) -> dict[str, np.ndarray]:
    datasets = {}
    for path in paths:
        if path.suffix not in (".npy", ".npz"):
            raise ValueError("Data files must be .npy arrays or .npz collections of arrays")
        loaded = np.load(path, allow_pickle=False)
        if isinstance(loaded, np.lib.npyio.NpzFile):
            with loaded:
                datasets.update({f"{path.resolve()}:{key}": loaded[key] for key in loaded.files})
        else:
            datasets[str(path.resolve())] = loaded
    return validate_datasets(datasets)


def preflight(config: Config):
    if not shutil.which("docker"):
        raise RuntimeError("Docker is required; no host execution fallback is enabled")
    checks = [["docker", "image", "inspect", config.sandbox_image]]
    for role in ROLES:
        checks.append(["docker", "inspect", "--format", "{{.State.Running}}",
                       getattr(config, f"{role}_container")])
    for command in checks:
        check = subprocess.run(command, capture_output=True, text=True, timeout=15)
        if check.returncode or ("--format" in command and check.stdout.strip() != "true"):
            raise RuntimeError("Build the sandbox image and start both agent containers; see README.md")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cycles", type=int, help="Number of complete D-then-G cycles (required for a new run)")
    parser.add_argument("--report-run", metavar="RUN_ID", help="Regenerate reports for an existing run without Docker or model calls")
    parser.add_argument("--n", type=int, default=2, help="Improvement iterations per phase (default: 2)")
    parser.add_argument("--retries", type=int, default=5, help="Retries after a failed attempt (default: 5)")
    parser.add_argument("--seed", type=int, default=0)
    data = parser.add_mutually_exclusive_group()
    data.add_argument("--data", type=Path, nargs="+", help="Held-out .npy/.npz arrays, each shaped (n, 100, 2)")
    data.add_argument("--demo", action="store_true", help="Explicitly use two synthetic demonstration datasets")
    parser.add_argument("--script-timeout", type=float, default=30)
    parser.add_argument("--agent-timeout", type=float, default=180)
    parser.add_argument("--sandbox-image", default="adversarial-science-sandbox:latest")
    parser.add_argument("--generator-container", default="agent-generator")
    parser.add_argument("--discriminator-container", default="agent-discriminator")
    parser.add_argument("--agent-command", default="python -m agent_support.agent_runner",
                        help="Command inside each container, consuming/returning JSON; no shell expansion")
    parser.add_argument("--memory", default="512m")
    parser.add_argument("--cpus", type=float, default=1)
    parser.add_argument("--metric", help="Optional importable module:factory implementing the Metric protocol")
    args = parser.parse_args(argv)
    try:
        if args.report_run:
            page = regenerate_reports(ROOT, args.report_run)
            print(f"Report: {page}")
            return
        if args.cycles is None:
            parser.error("--cycles is required for a new run")
        if not args.demo and not args.data:
            parser.error("provide --data or --demo for a new run")
        config = Config(**{key: getattr(args, key) for key in Config.__dataclass_fields__ if key != "agent_command"},
                        agent_command=tuple(shlex.split(args.agent_command)))
        if args.demo:
            rng = np.random.default_rng(config.seed)
            datasets = {"demo-normal": rng.normal(size=(256, 100, 2)),
                        "demo-shifted": rng.normal(loc=(1.5, -0.5), size=(256, 100, 2))}
        else:
            datasets = load_datasets(args.data)
        metric = None
        if args.metric:
            module, factory = args.metric.split(":", 1)
            metric = getattr(importlib.import_module(module), factory)()
        preflight(config)
        dealer = Dealer(config, datasets, metric=metric)
        dealer.run()
    except (RuntimeError, ValueError, OSError, ImportError, AttributeError, subprocess.TimeoutExpired) as error:
        parser.exit(1, f"Dealer: {error}\n")


if __name__ == "__main__":
    main()
