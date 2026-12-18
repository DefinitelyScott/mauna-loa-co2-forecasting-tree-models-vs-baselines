#!/usr/bin/env bash
#
# push.sh: verify, then commit and push the current state of the repo.
#
# Usage:
#   ./scripts/push.sh "fix: describe the change"
#   ./scripts/push.sh                # uses a default commit message
#
# Fails closed: it refuses to commit or push unless the test suite passes
# (including the check that every README number still reproduces) AND the
# experiment runs end to end. Run it from anywhere inside the repo.
set -euo pipefail

REPO="mauna-loa-co2-forecasting-tree-models-vs-baselines"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR/.."

# Prefer the project virtualenv if present. Override with PYTHON=... if desired.
if [ -z "${PYTHON:-}" ] && [ -x ".venv/bin/python" ]; then
    PYTHON=".venv/bin/python"
else
    PYTHON="${PYTHON:-python3}"
fi
MSG="${1:-chore: update $REPO}"

if ! git rev-parse --is-inside-work-tree >/dev/null 2>&1; then
    echo "ERROR: not a git repository. Run 'git init -b main' first." >&2
    exit 1
fi
if ! git remote get-url origin >/dev/null 2>&1; then
    echo "ERROR: no 'origin' remote configured." >&2
    echo "Set it once with:" >&2
    echo "  git remote add origin git@github.com:DefinitelyScott/$REPO.git" >&2
    exit 1
fi

echo "==> Running test suite"
"$PYTHON" -m pytest -q

echo "==> Running the experiment end to end (regenerates docs/figures/)"
"$PYTHON" run_experiment.py

if git diff --quiet && git diff --cached --quiet && [ -z "$(git ls-files --others --exclude-standard)" ]; then
    echo "==> No changes to commit. Pushing any unpushed commits."
else
    echo "==> Staging and committing changes"
    git add -A
    git commit -m "$MSG"
fi

BRANCH="$(git rev-parse --abbrev-ref HEAD)"
echo "==> Pushing $BRANCH to origin"
git push -u origin "$BRANCH"
echo "==> Done."
