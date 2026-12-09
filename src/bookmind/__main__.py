"""`python -m bookmind` is the same command as `bookmind`."""
import sys

from bookmind.cli.main import main

if __name__ == "__main__":
    sys.exit(main())
