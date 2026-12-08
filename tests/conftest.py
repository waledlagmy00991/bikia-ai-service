"""Test setup: keep the service away from the repo's data dir and give it a key."""

import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("DATA_DIR", tempfile.mkdtemp(prefix="bikia-tests-"))
os.environ.setdefault("AI_SERVICE_API_KEY", "test-key")
os.environ.setdefault("VISION_SIGLIP", "false")

import pytest  # noqa: E402


@pytest.fixture
def stub_nlp():
    """A stand-in for the spaCy pipeline: understand_query only reads doc.ents."""

    def nlp(_text):
        return SimpleNamespace(ents=[])

    return nlp


@pytest.fixture
def auth_headers():
    return {"Authorization": "Bearer test-key"}
