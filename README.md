# scilifelab-hackathon-20261201
Template repo for the AI Hackathon on 2026-12-01: https://www.scilifelab.se/event/hackathon-ai-agents-transforming-life-sciences-medicine-and-healthcare/

> **Participants:** create a new repository using this one as a template (top right corner of this page: Use this template -> Create a new repository) and fill in the sections below.

This is a very basic repo to help you get started. Feel free to change anything about it, but please follow the structure for presentation and the project description in this README file.

The technical part is on you.

## Team

_Fill out the info about your team._

**Team name:** _TBD_

| Name | Affiliation | GitHub |
|------|-------------|--------|
|      |             |        |

## Project description

_What problem are you solving, who is it for, and how do AI agents help? (2–5 sentences)_

## Results / demo

_Screenshot, GIF, or link to a demo video._

## Presentation

Put your slides in [`presentation/`](presentation/) — a PDF is preferred. If the slides live online, add the link to [`presentation/README.md`](presentation/README.md).

## How to run the code in this repository

```bash
# install uv: https://docs.astral.sh/uv/getting-started/installation/
uv sync                   # create .venv and install dependencies
cp .env.example .env      # add the API key from the organizers
uv run check_keys.py      # verify the key works
```

### Using Docker

Dealer uses two long-running agent containers. Each model sees only its own
workspace; Dealer runs submitted Python in separate, disposable containers with
networking disabled. Models use the existing Open LLM API configuration from
inside their agent containers.

```bash
# Configure each agent's API connection (fill in the key/model in each file)
cp .env.example agents/generator/.env.agent
cp .env.example agents/discriminator/.env.agent

# Build both agent images and the execution sandbox
docker compose --profile sandbox build

# Start the agents; Dealer invokes their model runners using docker exec
docker compose up -d generator discriminator

# Explicit synthetic-data smoke run, until real data is available
uv run Dealer.py --demo --cycles 1

# Evaluate on your held-out 2D datasets (.npy or .npz)
uv run Dealer.py --data /path/to/first.npy /path/to/second.npz --cycles 10 --n 2 --retries 5
```

### Dealer

`Dealer.py` first creates a generator that returns only zeros and a discriminator
that predicts `0.5`. Each cycle freezes G for `n` discriminator improvement
iterations, then freezes D for `n` generator improvement iterations. A candidate
replaces the incumbent only when its objective loss is strictly lower. Rejected
candidates remain in the agent's history. `--cycles` is required; `--n` defaults
to 2 and `--retries` to 5 retries after the initial failed attempt. Exhausting
retries records the failure, preserves the incumbent, and advances to the next
iteration. A failure to evaluate the incumbent at a phase boundary stops the run.

Each dataset must be a nonempty finite array of shape `(samples, 100, 2)`.
Each sample contains 100 coordinate pairs from a 2D distribution. A `.npz`
file can contain several such arrays. G receives the number of whole samples
as `inputs.n` and returns `(inputs.n, 100, 2)`. Dealer generates an equal number
of fake samples per dataset, shuffles whole real and fake samples, and asks D
for one probability of being fake per sample. D receives `(2 * samples, 100, 2)`
and returns `(2 * samples,)`. The existing `Inputs` / `run` / `Outputs(total=...)`
interface is preserved. The 100 coordinate pairs within each sample stay
together throughout mixing and scoring. G receives no real samples; D receives the mixed samples
only inside its execution sandbox. Neither model receives real-data files or
the opponent's code. These are evaluation datasets; no train/judge split or
independent judge is currently implemented.

The initial metric is binary cross-entropy, pooled over the balanced batches
from all datasets. D minimizes this value; G minimizes its negative (maximizing
D's loss). Chance D has cross-entropy `log(2)`. The current pair and each
candidate are compared with the same phase seed and frozen opponent. Code must
be deterministic for the same inputs/seed. To replace the metric, implement
`name`, `evaluate(labels, probabilities)`, and `objective(role, score)` as in
`BinaryCrossEntropy` in `Dealer.py`, then pass `--metric your_module:YourMetric`.
`objective` must return a finite loss to minimize for the requested role.

Dealer concatenates real and fake samples into a balanced `(2 * samples, 100, 2)`
batch along axis 0 and applies the same permutation to the whole samples and
its private labels (`0` real, `1` fake), shaped `(2 * samples,)`. Each label
describes the entire 100-point sample. D receives only the shuffled samples. Shuffling
uses a separate random secret stored only in `runs/<run-id>/state.json`;
agent manifests never contain shuffle seeds. This prevents a model from
reconstructing the labels from a published experiment or generator seed.

Each agent's folder is mounted read-only. Only Dealer publishes validated
submissions and updates their manifests:

```text
agents/generator/history/<run-id>/*.py
agents/generator/history/<run-id>/metadata.json
agents/discriminator/history/<run-id>/*.py
agents/discriminator/history/<run-id>/metadata.json
runs/<run-id>/state.json                 # Dealer only; never mounted into agents
runs/<run-id>/report.html                # Combined evolution report
runs/<run-id>/reports/<role>/<file>.html  # One report per validated Python file
runs/<run-id>/metrics.csv                # Decisions and exact before/after scores
runs/<run-id>/terminal.log               # Copy of the readable terminal output
```

### Reading the output and reports

Terminal output identifies the active implementation and frozen opponent at
each phase, then announces model generation, isolated validation, and evaluation.
Each decision shows the incumbent and candidate metric, selection loss, and
the change in loss. The outcomes mean:

- **ACCEPTED:** the candidate passed validation and strictly improved selection
  loss, so it becomes active.
- **NOT SELECTED (valid candidate):** the candidate passed validation but tied
  or scored worse. The previous implementation stays active; the candidate is
  retained for inspection. JSON metadata keeps the status name `rejected`.
- **FAILED:** generation, validation, or execution did not complete. The output
  names the stage and reason, then says whether it will retry or keep the
  incumbent after exhausting retries. A failed attempt has no successful score.

The metric `binary_cross_entropy` (BCE) is not an accuracy percentage. A D that
always predicts `0.5` has BCE about `0.693147`. D aims for lower BCE; G aims for
higher BCE. Selection loss is BCE for D and **negative BCE for G**, so lower
selection loss is always better. A negative G loss is expected. Custom metrics
use their own `objective(role, score)` function and receive a generic explanation.

Python filenames now describe their origin. For example,
`discriminator_v001_c001_i01_a01.py` means version 1, cycle 1, iteration 1,
attempt 1. `generator_v000_baseline.py` is the starting generator. Versions
increase when a validated file is published; retries that fail validation
are logged without publishing a Python file. Previous files are never overwritten.

Open the printed `runs/<run-id>/report.html` path in a browser. Dealer refreshes
the report after each attempt and at the end of the run, including failed or
interrupted runs. Refresh the browser to see progress while Dealer is running.
The report includes the currently selected files, their accepted parent lineage,
a filterable submission timeline, exact incumbent/candidate score comparisons,
failures, and a chronology naming both implementations in each evaluation.
Click any validated file for its individual report with the agent's rationale,
source diff against its parent, full source, and evaluation history. The report
and its CSV stay outside the agents' mounts and work offline without extra packages.

Compare decisions **within a phase**, where candidates share a frozen opponent
and batch seeds. Scores across phases describe different matchups. The report's
selected-pair score comes from an evaluation of the actual selected D and G,
even when the most recently evaluated candidate was rejected.

You can generate reports for an existing run without Docker or model/API calls:

```bash
uv run Dealer.py --report-run <run-id>
```

This also supports older runs with random filenames. It preserves their Python
files and metadata, using the recorded parent links and evaluations to explain
their history. Missing historical comparisons are shown as “Not recorded.”

The agent manifests retain source hashes, parent revision, rationale, phase,
iteration, status, failures, and evaluation history for each implementation.
Submissions pass the role-specific custom tool before publication; shared
validation/building code lives in `agent_support/submission_tool.py`. Tool
handlers never import or execute a candidate on the host. Runtime contract
checks and actual evaluation both run in fresh containers with no network,
read-only root filesystems, timeouts, and CPU/memory/process limits. The generator
sandbox gets its own source, sample count, and seed. The discriminator sandbox
gets its own source and an unlabeled mixed batch. Neither gets credentials or
the other's source/history.

Agent runners list installed packages and instruct models to use only those
packages and Python's standard library. To add dependencies, update
`pyproject.toml`, run `uv sync`, and rebuild all images. `--script-timeout`,
`--agent-timeout`, `--memory`, and `--cpus` control runtime limits.

To use a different model runner, set `--agent-command 'your command'`. Dealer
executes it inside the role's container without a shell. It receives JSON on
stdin containing `role`, a workspace-relative `history_dir`, cycle/phase/iteration,
`api_timeout`, and previous-attempt feedback. It must return exactly one JSON
object on stdout with `tool_name` (`submit_generator` or `submit_discriminator`),
`arguments` (a JSON string containing `body`), and optional `rationale`. Dealer
executes the tool handler and isolated validation; the model runner only generates
the tool call. Use stderr for runner diagnostics.

Run the local tests with `uv run python -m unittest discover -s tests -v`. Tests
use hand-authored fixtures and mocks for Docker/API boundaries; the `--demo`
command above exercises real containers and requires working API credentials.

### Model API connectivity

The two agent containers use separate bridge networks with external connectivity
enabled. They initiate outgoing HTTPS connections to the configured model API
(normally TCP port 443); no `ports:` mapping or Dockerfile `EXPOSE` instruction
is needed for these client requests. Dealer contacts their runners through
`docker exec`. Generated Python runs in separate sandboxes with `--network none`.

Set `OPENLLM_API_KEY` in **each** agent's `.env.agent` file and configure
`OPENLLM_BASE_URL` and, optionally, `OPENLLM_MODEL`. The root `.env` used by
`check_keys.py` is not automatically passed to the agent containers. After
changing these environment files, recreate the containers to apply the values:

```bash
docker compose up -d --force-recreate generator discriminator
```

### API key

The organizers provide a key for [SciLifeLab Open LLM](https://openllm.scilifelab.se/), an OpenAI-compatible API. Put it in `.env`, which git ignores, so never commit it:

| Variable | What it is |
|----------|------------|
| `OPENLLM_API_KEY` | Your Open LLM API key |
| `OPENLLM_BASE_URL` | Open LLM API address. Keep the default |
| `OPENLLM_MODEL` | Optional. The Open LLM model `check_keys.py` tests with. If empty, it uses the first available model |

`check_keys.py` prints `[OK]` with the available models, or `[FAIL]` with the error.
