"""
BookMind Discord bot - forwards messages to the web app's /api/ask (agent run over SSE).

Needs DISCORD_TOKEN in .env. The web app address comes from BOOKMIND_URL, or
http://localhost:<APP_PORT from config.py> (NOT 8080: that port belongs to llama-server).
"""
import json
import os
import sys

import discord
import httpx
from dotenv import load_dotenv

import config

load_dotenv()

TOKEN = os.getenv("DISCORD_TOKEN", "").strip()
BASE_URL = os.getenv("BOOKMIND_URL", f"http://localhost:{config.APP_PORT}").rstrip("/")
ASK_URL = f"{BASE_URL}/api/ask"

# One BookMind chat per Discord user: the server keeps the conversation history.
chat_ids: dict[str, str] = {}

intents = discord.Intents.default()
intents.message_content = True
client = discord.Client(intents=intents)


async def ask_bookmind(query: str, user_id: str) -> str:
    """Run one agent turn and return the final answer text (only `token` events are collected)."""
    answer = ""
    event = None
    body = {"query": query}
    if user_id in chat_ids:
        body["chat_id"] = chat_ids[user_id]

    async with httpx.AsyncClient(timeout=httpx.Timeout(600, connect=10)) as http:
        async with http.stream("POST", ASK_URL, json=body) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if line.startswith("event:"):
                    event = line[6:].strip()
                elif line.startswith("data:"):
                    try:
                        data = json.loads(line[5:].strip())
                    except json.JSONDecodeError:
                        continue
                    if event == "chat_id":
                        chat_ids[user_id] = data.get("chat_id")
                    elif event == "tool_call":
                        answer = ""   # text before a tool call is narration, not the answer
                    elif event == "token":
                        answer += data.get("text", "")
    return answer.strip()


@client.event
async def on_ready():
    print(f"Bot ready: {client.user} -> {ASK_URL}")


@client.event
async def on_message(message):
    if message.author.bot:
        return

    user_id = str(message.author.id)
    async with message.channel.typing():
        try:
            reply = await ask_bookmind(message.content, user_id) or "ไม่สามารถตอบได้ในขณะนี้"

            # Discord limit: 2000 chars per message
            chunk_size = 1900
            for i in range(0, len(reply), chunk_size):
                chunk = reply[i:i + chunk_size]
                if i == 0:
                    await message.reply(chunk)
                else:
                    await message.channel.send(chunk)
        except Exception as e:
            print(f"Error: {e}")
            await message.reply("ระบบขัดข้อง กรุณาลองใหม่")


if __name__ == "__main__":
    if not TOKEN:
        print("DISCORD_TOKEN is not set (add it to .env) - Discord bot not started.", file=sys.stderr)
        sys.exit(1)
    client.run(TOKEN)
