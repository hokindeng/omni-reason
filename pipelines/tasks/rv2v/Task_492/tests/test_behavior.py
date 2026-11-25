from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "eval"))
from self_test import TrackTests, PublicationTests
