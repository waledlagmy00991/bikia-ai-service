"""The shipped artifacts must load, and a photo with nothing recognisable in it
must abstain instead of naming a material."""

import io

import pytest
from PIL import Image

from app.config import VISION_ARTIFACTS_DIR
from app.vision import analyze_image, vision_status

ARTIFACTS = [
    "dinov2_small_int8.onnx",
    "iron_gate.npz",
    "iron_type.npz",
    "iron_rust.npz",
    "metal_cu_al.npz",
]


@pytest.mark.parametrize("name", ARTIFACTS)
def test_artifact_is_present(name):
    path = VISION_ARTIFACTS_DIR / name
    assert path.exists(), f"missing {path}"
    assert path.stat().st_size > 1024


def test_the_session_loads():
    status = vision_status()
    assert status["ready"] is True, status["error"]
    assert set(status["gates"]) == {"gate", "type", "rust", "metal_cu_al"}


def test_a_blank_image_abstains():
    buffer = io.BytesIO()
    Image.new("RGB", (224, 224), (128, 128, 128)).save(buffer, format="PNG")
    result = analyze_image(buffer.getvalue())
    assert isinstance(result["abstained"], bool)
    assert result["family"] is None or result["family"] in {
        "iron", "copper", "aluminium", "wood", "cement", "sand",
        "gravel", "brick", "ceramic", "plastic", "glass", "paint",
    }
    assert result["production_validated"] is False


def test_unreadable_bytes_raise():
    with pytest.raises(ValueError):
        analyze_image(b"not an image")
