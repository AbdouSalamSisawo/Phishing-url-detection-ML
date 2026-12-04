"""The vendored modules must match the ThreatLens AI backend (run with THREATLENS_BACKEND=<path to backend/>)."""
import os
from pathlib import Path

import pytest

from conftest import REPO

BACKEND = os.environ.get("THREATLENS_BACKEND")
pytestmark = pytest.mark.skipif(not BACKEND, reason="THREATLENS_BACKEND not set")


@pytest.mark.parametrize("module", ["feature_extractor", "explanation_service"])
def test_vendored_module_matches_backend(module):
    backend_src = (Path(BACKEND) / "app" / "services" / f"{module}.py").read_text(encoding="utf-8")
    vendored_src = (REPO / "threatlens_features" / f"{module}.py").read_text(encoding="utf-8")
    as_vendored = backend_src.replace("from app.services.", "from .").replace("from app.services import", "from . import")
    assert as_vendored == vendored_src, f"copy backend/app/services/{module}.py into threatlens_features/ again"
