import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "src"))

from ai_twin.app import launch

launch()