#!/usr/bin/env bash
# Launcher for the geometry server — invoked by Unity's GeometryClient.
# Automatically finds the conda environment and sets PYTHONPATH.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# Resolve conda Python
CONDA_ENV_NAME="${CONDA_ENV_NAME:-olp}"
for conda_root in "$HOME/miniforge3" "$HOME/mambaforge" "$HOME/miniconda3" "$HOME/anaconda3"; do
    candidate="$conda_root/envs/$CONDA_ENV_NAME/bin/python"
    if [ -x "$candidate" ]; then
        PYTHON="$candidate"
        break
    fi
done

if [ -z "${PYTHON:-}" ]; then
    echo "ERROR: Could not find conda env '$CONDA_ENV_NAME'" >&2
    exit 1
fi

export PYTHONPATH="$REPO_ROOT/src"
exec "$PYTHON" -m robotics_olp.server.geometry_server "$@"
