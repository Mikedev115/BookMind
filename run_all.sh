#!/bin/bash

# BookMind runner: starts the Web Server, and the Discord bot only when DISCORD_TOKEN is set.

DIR="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
cd "$DIR"

# 1. Virtual environment (.venv)
if [ -f ".venv/bin/activate" ]; then
    source .venv/bin/activate
else
    echo "Error: virtual environment (.venv) not found."
    echo "Create it with: python3 -m venv .venv && uv pip install --python .venv/bin/python -r requirements.txt"
    exit 1
fi

# 2. Settings: port from config.py, DISCORD_TOKEN from .env
PORT=$(python -c "import config; print(config.APP_PORT)")
if [ -z "$DISCORD_TOKEN" ] && [ -f ".env" ]; then
    DISCORD_TOKEN=$(grep -E '^DISCORD_TOKEN=' .env | tail -n1 | cut -d= -f2- | tr -d '"' | tr -d "'" | tr -d '[:space:]')
fi

cleanup() {
    echo ""
    echo "Stopping all services..."
    pkill -P $$
    exit
}
trap cleanup SIGINT SIGTERM

echo "------------------------------------------------"
echo "BookMind - http://localhost:${PORT}"
echo "------------------------------------------------"

# 3. Web server
python web_server.py &
WEB_PID=$!

if [ -n "$DISCORD_TOKEN" ]; then
    # Wait until the web app answers before starting the bot
    for _ in $(seq 1 60); do
        curl -s -o /dev/null "http://localhost:${PORT}/" && break
        sleep 1
    done
    echo "Starting Discord bot..."
    DISCORD_TOKEN="$DISCORD_TOKEN" python discord_bot.py &
else
    echo "DISCORD_TOKEN not set - Discord bot not started."
fi

# Run until the web server exits (or Ctrl+C)
wait $WEB_PID
cleanup
