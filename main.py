"""Convenience entry point: ``python main.py TICKER``."""

import sys

from monea.cli import main

if __name__ == "__main__":
    sys.exit(main())
