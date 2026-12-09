"""`bookmind chat` — a conversation in the terminal, ending with /exit.

History is kept here, not in the database: this is a terminal session, and every turn
still goes through the same agent and the same approval gate as the web UI.
"""
import sys

from bookmind.cli import common


def _prompt() -> str:
    try:
        return input("\nถาม> ").strip()
    except (EOFError, KeyboardInterrupt):
        return "/exit"


def run(args) -> int:
    from bookmind.cli.commands.ask import EXIT_NO_INDEX, EXIT_PROVIDER, _print, ask

    url = "" if getattr(args, "local", False) else common.service_url(args)
    where = f"service {url}" if url else "ในโปรเซสนี้ (local)"
    print(f"BookMind · {where} · /exit เพื่อจบ · /reset เพื่อเริ่มบทสนทนาใหม่ · /sources ดูแหล่งล่าสุด")

    history = []
    last_sources = []
    while True:
        line = _prompt()
        if not line:
            continue
        if line in ("/exit", "/quit"):
            return 0
        if line == "/reset":
            history, last_sources = [], []
            print("เริ่มบทสนทนาใหม่แล้ว")
            continue
        if line == "/sources":
            if not last_sources:
                print("ยังไม่มีแหล่งอ้างอิงในรอบนี้")
            for s in last_sources:
                print(f"  [{s.get('rank')}] {s.get('title') or 'ไม่ระบุ'}")
            continue

        answer, sources, meta, code = ask(line, args, history)
        if code == EXIT_NO_INDEX:
            return EXIT_NO_INDEX
        if code == EXIT_PROVIDER:
            continue                     # keep the session: the person can fix the provider and retry
        _print(answer, sources, meta, False)
        last_sources = sources
        if answer:
            history += [{"role": "user", "content": line}, {"role": "assistant", "content": answer}]
        sys.stdout.flush()
