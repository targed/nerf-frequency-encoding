#!/usr/bin/env bash
set -euo pipefail

echo "=== GitHub Repository Publisher ==="

if ! command -v gh >/dev/null 2>&1; then
    echo "Error: gh CLI is not installed."
    echo "Please install gh: https://cli.github.com/"
    exit 1
fi

if ! gh auth status >/dev/null 2>&1; then
    echo "GitHub CLI is not logged in or token is expired."
    echo "Please run: gh auth login -h github.com"
    echo "Then rerun this script."
    exit 1
fi

REPO_NAME="${1:-nerf-frequency-encoding}"
VISIBILITY="${2:-private}"

if git remote get-url origin >/dev/null 2>&1; then
    echo "Remote 'origin' already configured: $(git remote get-url origin)"
    echo "Pushing current branch to origin..."
    git push -u origin HEAD
else
    echo "Creating GitHub repository: $REPO_NAME ($VISIBILITY)..."
    gh repo create "$REPO_NAME" "--$VISIBILITY" --source=. --remote=origin --push
fi

echo "Successfully pushed repository to GitHub!"
