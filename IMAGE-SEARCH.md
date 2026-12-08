# Image search

One photo in, listings out. The photo decides one thing only, which material it
is. Condition, place and price come from the request, and the same engine that
answers text and voice does the matching, so the image path cannot return a
listing the text path would not.

    POST /ai/image-search      Authorization: Bearer <AI_SERVICE_API_KEY>
    Content-Type: multipart/form-data

    image         required   jpeg, png, webp, heic
    city          optional   Arabic or English, e.g. القاهرة
    governorate   optional
    condition     optional   new | used | scrap, or the Arabic words the text path knows
    min_price     optional   number
    max_price     optional   number
    top_k         optional   1..100, default 20

The response is the `/ai/search` response with two additions:

    concept   the taxonomy concept the photo resolved to, e.g. iron_steel
    image     family, family_source, family_confidence, form, rust, material,
              message_ar, abstained, production_validated

When the photo does not clearly show a material the route answers **200** with
`status: "NO_MATERIAL"`, empty listing ids and `image.message_ar` holding the
Arabic hint. It never picks a material it cannot see.

    GET /ai/image-search/status    same bearer key; what the vision side loaded

## Settings

All optional, and every default is correct inside the container.

| setting | default | meaning |
| --- | --- | --- |
| `VISION_SIGLIP` | `true` | the family step. With it off the model can only say "iron" or "not iron", and it is wrong on photos outside its own set (a red brick wall scores iron 1.000), so leave it on |
| `VISION_SIGLIP_MODEL` | `google/siglip-base-patch16-224` | the zero-shot model |
| `VISION_ARTIFACTS_DIR` | `<repo>/app/vision/artifacts` | the ONNX encoder and the four heads |
| `MAX_IMAGE_UPLOAD_BYTES` | `15728640` (15 MB) | upload cap, 413 above it |

## What deploys where

- The artifacts live at `app/vision/artifacts/` and the Dockerfiles already
  `COPY app ./app`, so they are inside the image at `/app/app/vision/artifacts`.
  No Dockerfile or compose change is needed, and nothing has to be mounted.
- `HF_HOME=/cache/huggingface` is already set in every Dockerfile and in the
  compose file, so the SigLIP weights land in the existing cache volume.
- First start downloads `google/siglip-base-patch16-224` once, about 370 MB, the
  same way the e5 embedding model and Whisper already download. Until it lands
  the family step falls back to the iron gate, and `/ai/image-search/status`
  says so. Warm the cache before the first real traffic if you want the first
  request to be fast.
- The image grows by about 24 MB of artifacts.

## Tests

    pip install -r requirements-dev.txt
    python -m pytest tests -q

49 tests, about 3 seconds, no model download and no network: the engine tests
use a stub embedder and the route tests use a stub vision model. The artifact
test loads the real ONNX file and checks that a blank image abstains.

## Honest limits

- `production_validated` is `false` everywhere. The family step is zero-shot, not
  trained on BIKIA's own photos, so it is a hint, not a confirmation.
- The iron heads (form, rust) come from a small training set. They abstain often
  on purpose; an abstain is not a bug.
- Nothing here checks grade, quantity, price, reuse or safety. A photo says
  "this looks like cement", never "this is 50 tonnes of Portland cement".

## Wiring from the backend, at deploy time

The Express side keeps owning listings, auth and email. It calls this service:

    POST <AI_SERVICE_URL>/ai/image-search
    Authorization: Bearer <AI_SERVICE_API_KEY>
    multipart: image, plus whatever filters the buyer set

and shows `exact_listing_ids` (falling back to `alternative_listing_ids` with
`alt_reason` as the caption) the same way it already renders `/ai/search`.
