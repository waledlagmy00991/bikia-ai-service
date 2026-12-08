"""One photo in, the material family out.

Ported from the deploy bundle (models/computer-vision/app/main.py) so the service
and the bundle cannot drift: the same cascade, the same heads, the same abstain
rules.

  1. family  SigLIP zero-shot over the 12 families when it is available,
             otherwise the iron gate, which can only say "iron" or "not iron"
  2. metal   the iron gate, then the copper/aluminium head
  3. iron    the form head and the rust head
  4. other   name the family and say nothing about form or rust

Every level abstains rather than guesses. Nothing here checks grade, quantity,
price or safety, and the photo is never written to disk.
"""

from __future__ import annotations

import io
import logging
import threading
from typing import Any, Dict, Optional

import numpy as np
import onnxruntime as ort
from PIL import Image

from ..config import VISION_ARTIFACTS_DIR, VISION_SIGLIP, VISION_SIGLIP_MODEL

logger = logging.getLogger(__name__)

MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)

#: a phone photo is a few megapixels; anything past this is not a listing photo
MAX_PIXELS = 40_000_000

NOTE = "التخمين ده جاي من موديل اتدرّب على مجموعة صور صغيرة، فاعتبره تلميح مش تأكيد."
NOTE_ZS = "التخمين ده من موديل عام (zero-shot) مش من صور اتدرّبنا عليها، فاعتبره تلميح مش تأكيد."

TYPE_AR = {
    "rebar": "سيخ حديد تسليح",
    "pipe": "ماسورة حديد",
    "sheet": "ألواح صاج",
    "beam": "كمرة أو زاوية",
    "wire": "سلك حديد",
    "scrap": "خردة حديد مخلوطة",
    "object": "قطعة حديد مش من أشكال البناء المعروفة",
}
RUST_AR = {
    "none": "مفيش صدأ باين",
    "light": "صدأ خفيف",
    "medium": "صدأ متوسط",
    "heavy": "صدأ كتير",
}
FAMILY_AR = {
    "iron": "حديد",
    "copper": "نحاس",
    "aluminium": "ألومنيوم",
    "wood": "خشب",
    "cement": "أسمنت أو خرسانة",
    "sand": "رمل",
    "gravel": "زلط",
    "brick": "طوب",
    "ceramic": "سيراميك",
    "plastic": "بلاستيك",
    "glass": "إزاز",
    "paint": "دهانات",
}
FAMILIES = [
    "iron",
    "copper",
    "aluminium",
    "wood",
    "cement",
    "sand",
    "gravel",
    "brick",
    "ceramic",
    "plastic",
    "glass",
    "paint",
]
FAMILY_PROMPTS = {
    "iron": ["a photo of iron", "a photo of steel", "a photo of rusty iron metal", "a photo of an iron bar or pipe"],
    "copper": ["a photo of copper", "a photo of copper metal", "a photo of copper wire or pipe", "a photo of a reddish copper object"],
    "aluminium": ["a photo of aluminium", "a photo of aluminum", "a photo of aluminium metal", "a photo of a silver aluminium profile"],
    "wood": ["a photo of wood", "a photo of timber planks", "a photo of wooden boards"],
    "cement": ["a photo of cement", "a pile of cement powder", "a photo of cement bags"],
    "sand": ["a photo of sand", "a pile of construction sand", "a photo of yellow sand"],
    "gravel": ["a photo of gravel", "a pile of crushed stone", "a photo of aggregate stones"],
    "brick": ["a photo of bricks", "a stack of red bricks", "a photo of brick blocks"],
    "ceramic": ["a photo of ceramic tiles", "a photo of ceramic material", "a stack of ceramic tiles"],
    "plastic": ["a photo of plastic", "a pile of plastic waste", "a photo of plastic pipes"],
    "glass": ["a photo of glass", "a sheet of glass", "a photo of broken glass pieces"],
    "paint": ["a bucket of paint", "a photo of paint cans", "a photo of paint"],
}

#: measured on the bundle's own set: 0.939 of metal photos land on a metal family,
#: 0.113 of non-metal photos do
SIGLIP_GATE = 0.20

_state: Dict[str, Any] = {
    "session": None,
    "heads": {},
    "error": None,
    "siglip": None,
    "siglip_error": None,
}
_lock = threading.Lock()


class VisionUnavailable(RuntimeError):
    """The ONNX artifacts could not be loaded."""


def _load_heads() -> None:
    for name in ("gate", "type", "rust", "metal_cu_al"):
        filename = f"iron_{name}.npz" if name in ("gate", "type", "rust") else "metal_cu_al.npz"
        z = np.load(VISION_ARTIFACTS_DIR / filename, allow_pickle=True)
        _state["heads"][name] = {
            "coef": z["coef"],
            "intercept": z["intercept"],
            "classes": [str(c) for c in z["classes"]],
            "gate": float(z["gate"]),
        }


def _load() -> None:
    if _state["session"] is not None or _state["error"]:
        return
    with _lock:
        if _state["session"] is not None or _state["error"]:
            return
        try:
            options = ort.SessionOptions()
            options.intra_op_num_threads = 1
            options.inter_op_num_threads = 1
            _state["session"] = ort.InferenceSession(
                str(VISION_ARTIFACTS_DIR / "dinov2_small_int8.onnx"),
                options,
                providers=["CPUExecutionProvider"],
            )
            _load_heads()
        except Exception as exc:  # noqa: BLE001 - any load failure means "no vision"
            _state["error"] = f"{type(exc).__name__}: {exc}"
            logger.warning("vision artifacts unavailable: %s", _state["error"])


def _vec(output: Any) -> Any:
    for attr in ("image_embeds", "text_embeds", "pooler_output"):
        value = getattr(output, attr, None)
        if value is not None:
            return value
    if isinstance(output, (tuple, list)):
        return output[0]
    return output


def _load_siglip() -> None:
    """The family step. On by default; without it the gate can only say "iron"."""
    if _state["siglip"] is not None or _state["siglip_error"]:
        return
    with _lock:
        if _state["siglip"] is not None or _state["siglip_error"]:
            return
        if not VISION_SIGLIP:
            _state["siglip_error"] = "disabled"
            return
        try:
            import torch
            from transformers import AutoModel, AutoProcessor

            torch.set_num_threads(1)
            processor = AutoProcessor.from_pretrained(VISION_SIGLIP_MODEL)
            model = AutoModel.from_pretrained(VISION_SIGLIP_MODEL).eval()
            texts = []
            for family in FAMILIES:
                inputs = processor(
                    text=FAMILY_PROMPTS[family],
                    padding="max_length",
                    truncation=True,
                    return_tensors="pt",
                )
                with torch.no_grad():
                    features = _vec(model.get_text_features(**inputs))
                texts.append(torch.nn.functional.normalize(features, dim=-1).mean(0))
            text_matrix = torch.nn.functional.normalize(torch.stack(texts), dim=-1).numpy()
            _state["siglip"] = {
                "processor": processor,
                "model": model,
                "text": text_matrix,
                "torch": torch,
                "scale": float(model.logit_scale.exp()),
                "bias": float(model.logit_bias),
            }
        except Exception as exc:  # noqa: BLE001 - fall back to the gate
            _state["siglip_error"] = f"{type(exc).__name__}: {exc}"
            logger.warning("SigLIP family step unavailable, falling back to the iron gate: %s", _state["siglip_error"])


def _open_image(data: bytes) -> Image.Image:
    image = Image.open(io.BytesIO(data))
    width, height = image.size
    if not width or not height:
        raise ValueError("empty_image")
    if width * height > MAX_PIXELS:
        raise ValueError("image_too_large")
    return image.convert("RGB")


def _embed(data: bytes, size: int = 224) -> np.ndarray:
    image = _open_image(data)
    width, height = image.size
    scale = size / min(width, height)
    image = image.resize(
        (max(size, int(round(width * scale))), max(size, int(round(height * scale)))),
        Image.BICUBIC,
    )
    width, height = image.size
    left, top = (width - size) // 2, (height - size) // 2
    array = np.asarray(image.crop((left, top, left + size, top + size)), np.float32) / 255.0
    tensor = ((array - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)
    output = _state["session"].run(None, {"pixel_values": tensor})[0]
    features = np.concatenate([output[:, 0], output[:, 1:].mean(1)], 1)
    return features / np.linalg.norm(features, axis=1, keepdims=True)


def _siglip_probs(data: bytes) -> np.ndarray:
    state = _state["siglip"]
    image = _open_image(data)
    inputs = state["processor"](images=[image], return_tensors="pt")
    with state["torch"].no_grad():
        features = _vec(state["model"].get_image_features(**inputs))
    features = state["torch"].nn.functional.normalize(features, dim=-1).numpy()
    logits = state["scale"] * (features @ state["text"].T) + state["bias"]
    logits = logits - logits.max(1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(1, keepdims=True))[0]


def _proba(head: Dict[str, Any], vector: np.ndarray) -> np.ndarray:
    logits = vector @ head["coef"].T + head["intercept"]
    logits = logits - logits.max(1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(1, keepdims=True))[0]


def _out(family: Optional[str], source: str, confidence: float, branch: str, **extra: Any) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "family": family,
        "family_source": source,
        "family_confidence": round(float(confidence), 3),
        "branch": branch,
        "material": None,
        "form": None,
        "rust": None,
        "abstained": False,
        "production_validated": False,
    }
    result.update(extra)
    return result


def analyze_image(data: bytes) -> Dict[str, Any]:
    """Run the cascade on one image and return the bundle's response shape."""
    _load()
    _load_siglip()
    if _state["session"] is None:
        raise VisionUnavailable(_state["error"] or "vision artifacts are not loaded")

    try:
        vector = _embed(data)
    except ValueError:
        raise
    except Exception as exc:  # noqa: BLE001 - bytes that are not an image are the caller's error
        raise ValueError("unreadable_image") from exc

    # ---- step 1: family ---------------------------------------------------
    if _state["siglip"]:
        probabilities = _siglip_probs(data)
        index = int(probabilities.argmax())
        family: Optional[str] = FAMILIES[index]
        confidence, source = float(probabilities[index]), "siglip"
        if confidence < SIGLIP_GATE:
            family = None
    else:
        gate = _proba(_state["heads"]["gate"], vector)
        p_iron = float(gate[_state["heads"]["gate"]["classes"].index("iron")])
        source = "iron_gate"
        if p_iron >= _state["heads"]["gate"]["gate"]:
            family, confidence = "iron", p_iron
        else:
            # Without the zero-shot step we can say "not iron" and nothing more: a
            # binary copper/aluminium head has to answer one of the two for a wooden
            # board, which is exactly the plausible-but-wrong answer to avoid.
            family, confidence = None, 1.0 - p_iron

    if family is None:
        message = (
            "الصورة دي مش واضح إنها حديد، ومش هأكد خامة من صورة زي دي، محتاج صورة أقرب أو تجربة مغناطيس. " + NOTE
            if source == "iron_gate"
            else "مش قادر أحدد الخامة من الصورة دي، محتاج صورة أقرب. " + NOTE_ZS
        )
        return _out(None, source, confidence, "abstained", abstained=True, message_ar=message)

    # ---- step 3: iron -----------------------------------------------------
    if family == "iron":
        type_probs = _proba(_state["heads"]["type"], vector)
        rust_probs = _proba(_state["heads"]["rust"], vector)
        type_head, rust_head = _state["heads"]["type"], _state["heads"]["rust"]
        type_index, rust_index = int(type_probs.argmax()), int(rust_probs.argmax())
        result = _out(
            "iron",
            source,
            confidence,
            "iron",
            material="iron",
            form_confidence=round(float(type_probs[type_index]), 3),
            rust_confidence=round(float(rust_probs[rust_index]), 3),
            form_top3=[
                {"form": type_head["classes"][i], "p": round(float(type_probs[i]), 3)}
                for i in np.argsort(-type_probs)[:3]
            ],
            rust_top3=[
                {"rust": rust_head["classes"][i], "p": round(float(rust_probs[i]), 3)}
                for i in np.argsort(-rust_probs)[:3]
            ],
        )
        parts = ["الصورة شكلها حديد."]
        if type_probs[type_index] >= type_head["gate"]:
            result["form"] = type_head["classes"][type_index]
            parts.append(f"أقرب شكل: {TYPE_AR.get(result['form'], result['form'])}.")
        else:
            parts.append("مش قادر أحدد شكل الحديد من الصورة دي، محتاج صورة أقرب.")
        level = rust_head["classes"][rust_index]
        if rust_probs[rust_index] >= rust_head["gate"] and level in ("none", "heavy"):
            result["rust"] = level
            parts.append(f"حالة السطح: {RUST_AR[level]}.")
        elif rust_probs[rust_index] >= rust_head["gate"]:
            parts.append("باين على السطح صدأ، بس مش هأقدر أحدد مستواه من الصورة دي.")
        else:
            parts.append("مستوى الصدأ مش واضح من الصورة دي.")
        if result["form"] is None and result["rust"] is None:
            result["abstained"] = True
        parts.append(NOTE)
        result["message_ar"] = " ".join(parts)
        return result

    # ---- step 4: not iron -------------------------------------------------
    if family in ("copper", "aluminium", "metal_other"):
        metal_probs = _proba(_state["heads"]["metal_cu_al"], vector)
        metal_index = int(metal_probs.argmax())
        metal_head = _state["heads"]["metal_cu_al"]
        named = metal_head["classes"][metal_index] if metal_probs[metal_index] >= metal_head["gate"] else None
        result = _out(
            None if family == "metal_other" else family,
            source,
            confidence,
            "metal_other",
            material=named,
            metal_confidence=round(float(metal_probs[metal_index]), 3),
            metal_top2=[
                {"metal": metal_head["classes"][i], "p": round(float(metal_probs[i]), 3)}
                for i in np.argsort(-metal_probs)[:2]
            ],
        )
        if named:
            result["message_ar"] = f"الصورة شكلها {FAMILY_AR[named]}، ومش حديد. " + NOTE
        else:
            result["abstained"] = True
            guess = FAMILY_AR.get(family)
            result["message_ar"] = (
                "الصورة دي معدن مش حديد، بس مش هأكد إذا كانت نحاس ولا ألومنيوم "
                "من الصورة دي، محتاج صورة أقرب أو تجربة مغناطيس. " + NOTE
                if not guess
                else f"الصورة أقرب لـ {guess}، بس مش هأكد من صورة زي دي، محتاج صورة أقرب أو تجربة مغناطيس. " + NOTE
            )
        return result

    if family in FAMILY_AR:
        return _out(
            family,
            source,
            confidence,
            "non_metal",
            material=family,
            message_ar=f"الصورة أقرب لـ {FAMILY_AR[family]}، ومش حديد. " + NOTE_ZS,
        )

    return _out(
        None,
        source,
        confidence,
        "abstained",
        abstained=True,
        message_ar="مش قادر أحدد الخامة من الصورة دي، محتاج صورة أقرب. " + NOTE,
    )


def vision_status() -> Dict[str, Any]:
    """What the vision side has loaded, for the status route and for deploys."""
    _load()
    _load_siglip()
    ready = _state["session"] is not None
    return {
        "ready": ready,
        "error": _state["error"],
        "artifacts_dir": str(VISION_ARTIFACTS_DIR),
        "family_step": "siglip" if _state["siglip"] else "iron_gate",
        "siglip": {
            "enabled": bool(VISION_SIGLIP),
            "available": _state["siglip"] is not None,
            "model": VISION_SIGLIP_MODEL,
            "note": _state["siglip_error"],
        },
        "gates": {name: head["gate"] for name, head in _state["heads"].items()},
        "production_validated": False,
    }
