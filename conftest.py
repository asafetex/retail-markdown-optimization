"""Pytest configuration.

Ensures the repository root is importable (so `import src...` works) regardless
of where pytest is invoked from.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
