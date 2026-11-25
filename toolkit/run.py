"""Create, read, validate, inspect and export video-to-video task data on CPU."""
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from omni_data.__main__ import main

if __name__ == '__main__':
    raise SystemExit(main())
