"""Test setup: put research/ and the earlier stages on the import path."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = ROOT.parent
sys.path.insert(0, str(ROOT / "research"))
sys.path.insert(0, str(REPO_ROOT / "stage-0a" / "research"))
sys.path.insert(0, str(REPO_ROOT / "stage-0b" / "research"))
