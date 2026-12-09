"""Old entry point, kept so an existing habit keeps working.

Use `bookmind serve` — this shim forwards every argument and goes away in the
next release.
"""
import sys

from bookmind.cli.main import main

if __name__ == "__main__":
    print("web_server.py → bookmind serve (ตัวนี้จะถูกถอดในรุ่นถัดไป)", file=sys.stderr)
    sys.exit(main(["serve", *sys.argv[1:]]))
