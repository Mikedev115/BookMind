#!/bin/bash
# BookMind runner: starts the service — the web UI, /v1 for other agents, and POST /mcp.
set -eu

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

if [ ! -x ".venv/bin/python" ]; then
    echo "Error: virtual environment (.venv) not found."
    echo "Create it with: python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt"
    exit 1
fi

exec .venv/bin/python -m bookmind serve
