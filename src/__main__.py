"""Run the app as ``python -m src`` from the project root (stable with Cursor/VS Code debugpy)."""

from __future__ import annotations

import sys
from pathlib import Path

_root = Path(__file__).resolve().parent.parent
if str(_root) not in sys.path:
    sys.path.insert(0, str(_root))

from src.main import main

raise SystemExit(main())
