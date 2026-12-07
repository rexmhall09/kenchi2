"""Make ``train`` importable when tests run without ``python -m``."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
