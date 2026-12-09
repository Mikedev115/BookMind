"""Old entry point, kept so an existing habit keeps working.

Use `bookmind index` — this shim forwards every argument and goes away in the
next release.
"""
import sys

from bookmind.cli.main import main

if __name__ == "__main__":
    print("build_index.py → bookmind index (ตัวนี้จะถูกถอดในรุ่นถัดไป)", file=sys.stderr)
    sys.exit(main(["index", *sys.argv[1:]]))
