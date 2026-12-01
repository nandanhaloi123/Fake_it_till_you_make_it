#!/usr/bin/env bash
set -euo pipefail

# Where the worktrees go (relative to the repo root)
AGENTS_DIR="agents"
BASE_BRANCH="$(git rev-parse --abbrev-ref HEAD)"   # branch to start from

mkdir -p "$AGENTS_DIR"

# Keep the agents/ folder out of the main repo's status
# (local-only, doesn't touch your .gitignore)
grep -qxF "/$AGENTS_DIR/" .git/info/exclude 2>/dev/null \
  || echo "/$AGENTS_DIR/" >> .git/info/exclude

for agent in generator discriminator; do
  path="$AGENTS_DIR/$agent"
  if [ -d "$path" ]; then
    echo "skip: $path already exists"
    continue
  fi
  git worktree add "$path" -b "agent/$agent" "$BASE_BRANCH"
  echo "created: $path (branch agent/$agent)"
done

git worktree list
