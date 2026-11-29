#!/usr/bin/env bash
# Commit and push the results of a full run from a workflow.
#
#   bash scripts/commit_reports.sh "Results of the full run"
#
# Saves reports/ and the results block of the README. Does nothing when nothing changed. If someone
# pushed in the meantime, it updates the local branch and tries again, so results are never lost to
# a race.
set -euo pipefail

message="${1:?usage: commit_reports.sh <commit message>}"
branch="${GITHUB_REF_NAME:-main}"
pause="${COMMIT_RETRY_SECONDS:-5}"

git config user.name "github-actions[bot]"
git config user.email "41898282+github-actions[bot]@users.noreply.github.com"

python scripts/readme_results.py
git add -- reports README.md
if git diff --cached --quiet; then
  echo "Nothing new to commit."
  exit 0
fi
git commit --quiet -m "$message"

for attempt in 1 2 3 4 5; do
  if git push --quiet origin "HEAD:${branch}"; then
    echo "Pushed to ${branch}."
    exit 0
  fi
  echo "Push rejected (attempt ${attempt} of 5); updating and trying again."
  git pull --quiet --rebase origin "${branch}"
  sleep $((attempt * pause))
done
echo "::error title=Could not save the results::The push was rejected five times in a row."
exit 1
