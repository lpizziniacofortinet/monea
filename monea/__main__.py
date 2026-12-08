import sys

from monea.cli import main

if __name__ == "__main__":  # guard: 'monea calibrate' starts worker processes, which re-import this module
    sys.exit(main())
