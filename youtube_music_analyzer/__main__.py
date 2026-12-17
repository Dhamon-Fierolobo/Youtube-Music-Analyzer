"""Enable running the package as a module: ``python -m youtube_music_analyzer``."""

import sys

from .main import main

if __name__ == "__main__":
    sys.exit(main())
