# Launching the Generator and Discriminator Agents

Each agent runs in its own git worktree, in its own terminal, with its own environment. This guide covers setup, launch, verification, and shutdown.

> **Assumption:** the commands below use `claude` as the agent command. If you use a different tool, replace it wherever you see `<AGENT_CMD>`.

## Layout

```
repo/
├── agents/
│   ├── generator/       # branch agent/generator
│   └── discriminator/   # branch agent/discriminator
└── setup_worktrees.sh
```

## 1. One-time setup

From the repo root (the repo needs at least one commit):

```bash
chmod +x setup_worktrees.sh
./setup_worktrees.sh
git worktree list      # should list both agent worktrees
```

## 2. Per-agent environment (recommended)

Give each agent its own env file so config, keys, and ports never mix.

`agents/generator/.env.agent`
```bash
AGENT_NAME=generator
PORT=8101
# CLAUDE_CONFIG_DIR=$HOME/.agent-config/generator   # separate settings/memory (Claude Code)
```

`agents/discriminator/.env.agent`
```bash
AGENT_NAME=discriminator
PORT=8102
# CLAUDE_CONFIG_DIR=$HOME/.agent-config/discriminator
```

Add `.env.agent` to `.git/info/exclude` so it is never committed.

If you use Python, create a separate virtual environment inside each worktree:

```bash
cd agents/generator     && python -m venv .venv && cd -
cd agents/discriminator && python -m venv .venv && cd -
```

## 3. Launch each agent

Open **two separate terminals**. Never start both from the same shell.

### Terminal 1: Generator

```bash
cd agents/generator
set -a; source .env.agent; set +a
source .venv/bin/activate        # skip if not using Python
<AGENT_CMD>                      # e.g. claude
```

### Terminal 2: Discriminator

```bash
cd agents/discriminator
set -a; source .env.agent; set +a
source .venv/bin/activate        # skip if not using Python
<AGENT_CMD>                      # e.g. claude
```

## 4. Launch both with tmux (optional)

Run from the repo root:

```bash
tmux new-session -d -s agents -n generator \
  "cd agents/generator && set -a && . ./.env.agent && set +a && <AGENT_CMD>; bash"

tmux new-window -t agents -n discriminator \
  "cd agents/discriminator && set -a && . ./.env.agent && set +a && <AGENT_CMD>; bash"

tmux attach -t agents
```

Switch between them with `Ctrl-b n` (next window) or `Ctrl-b p` (previous). Detach with `Ctrl-b d`.

## 5. Verify isolation

In each agent's terminal:

```bash
pwd                          # must end in agents/generator or agents/discriminator
git branch --show-current    # agent/generator or agent/discriminator
echo $AGENT_NAME $PORT       # matches that agent's env file
```

## 6. Stronger isolation with Docker (optional)

Worktrees prevent accidental overlap, but an agent with shell access can still `cd` into the other folder. To block that, mount only one worktree per container:

```bash
# Generator
docker run --rm -it \
  -v "$PWD/agents/generator:/work" -w /work \
  --env-file agents/generator/.env.agent \
  -p 8101:8101 \
  my-agent-image <AGENT_CMD>

# Discriminator (run in a second terminal)
docker run --rm -it \
  -v "$PWD/agents/discriminator:/work" -w /work \
  --env-file agents/discriminator/.env.agent \
  -p 8102:8102 \
  my-agent-image <AGENT_CMD>
```

Note: a worktree's `.git` file points back to the main repo's `.git` directory, so git commands inside a container may fail unless you also mount it. If you need git inside the container, mount the main `.git` directory read-write, or clone separately instead of using worktrees.

## 7. Stop the agents

- Exit each agent normally (`Ctrl-C` / `exit`).
- tmux: `tmux kill-session -t agents`

## 8. Review and merge results

```bash
git log agent/generator --oneline
git log agent/discriminator --oneline

git merge agent/generator
git merge agent/discriminator
```

## 9. Clean up

```bash
git worktree remove agents/generator
git worktree remove agents/discriminator
git branch -D agent/generator agent/discriminator
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `fatal: invalid reference` when creating worktrees | Make at least one commit first. |
| Port already in use | Change `PORT` in one of the `.env.agent` files. |
| Agent edits the wrong folder | Check `pwd` before launching; always `cd` into the worktree first. |
| Settings or memory shared between agents | Set a separate config directory per agent (see step 2). |
