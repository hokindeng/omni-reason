"""Load the task-level sealed recipe; no runtime state enters sample identity."""
import json
from pathlib import Path

def load_config():
    return json.loads((Path(__file__).resolve().parents[2] / 'config.json').read_text())
