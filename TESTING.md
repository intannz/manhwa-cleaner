# Verification report — v0.1.0

Tested on Python 3.12, RapidOCR 3.10.1, ONNX Runtime 1.32, OpenCV 4.14, and psd-tools 1.29.0.

## Unit tests — 6 passed

1. Dialogue cleaning, ST masking, SFX keep/remove, and unchanged bubble/background pixels on a synthetic oval.
2. PSD composite matches cleaned RGB pixel-for-pixel; hiding cleaning layers restores RAW; tall PSD splitting works.
3. Gradient reconstruction on a synthetic system-window-like background.
4. Overlapping tile coverage / duplicate regions.
5. No rectangular fallback on empty text masks.
6. Automatic class assignment for ordinary artificial dialogue, ST, and oversized SFX.

## Actual OCR smoke test

A self-generated 760 × 750 image contained two speech bubbles, a Korean ST label and one oversized outlined SFX. The selected RapidOCR PP-OCRv4 detection model and both PP-OCRv5 recognition models were downloaded and run.

| Detected text | Assigned class |
|---|---|
| 안녕하세요! | dialogue |
| Hello world! | dialogue |
| 작은 글씨 | st |
| BAM! | sfx |

- SFX keep: its test region stayed pixel-identical to RAW. The PSD has RAW, dialogue and ST layers.
- SFX remove: its test region changed, and the PSD has the additional SFX layer.
- PSD composites reopened with psd-tools matched the respective PNG previews exactly.

## Not verified

- Real Korean/English manhwa chapters, dense stylized lettering, textured scenes, transparent system windows, or overlapping bubble outlines.
- Big-LaMa checkpoint loading and CUDA inference in Colab.
- Actual Photoshop application behavior; PSD format was verified with psd-tools, not Photoshop.
- Colab notebook execution itself; the equivalent Python pipeline was exercised locally.

A real chapter benchmark is needed before describing the cleaning as production-ready.
