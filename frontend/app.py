"""Shim for the README's `streamlit run frontend/app.py` path.

The canonical UI is the repo-root ``app.py`` -- it is the HuggingFace Spaces
entry point and the only one that supports both in-process and API-backed
modes. This file used to be a near-duplicate of it and had already drifted;
running the root module instead means the two cannot drift again.

``runpy`` is what replays the script: a Streamlit page *is* its top-level code,
so importing it would run once and then be a no-op on every rerun.
"""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

runpy.run_path(str(_ROOT / "app.py"), run_name="__main__")
