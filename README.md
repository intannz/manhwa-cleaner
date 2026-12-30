# Manhwa Cleaner

A standalone cleaning-only toolkit for Korean and English manhwa. No translation, typesetting, scraping, or private CL–TS code. Designed for original or otherwise authorized image material.

> **Experimental v0.1.0.** Inspect the mask previews and layered PSD before using the result. Real artwork quality varies with lettering, OCR recall, bubble geometry, and inpainting.

## What it does

- RapidOCR PP-OCRv4 text detection at overlapping tile windows and multiple scales; PP-OCRv5 Korean and English recognition (auto / Korean / English).
- Dialogue and small text (ST) are targeted for removal. SFX can be preserved or cleaned.
- Closed-contour bubble evidence, conservative glyph-level masks, local flat color / gradient reconstruction, and optional Big-LaMa inpainting on artwork.
- No rectangle-wide fallback when ink segmentation fails; detected but unmasked regions are written to the report.
- Layered PSD, not JSX or a flattened PNG: original image at the bottom, separate transparent raster cleaning layers for dialogue/windows, ST and SFX. No pixels outside the final masks are intentionally changed.
- Long strips remain full resolution and are split into PSD segments only when necessary.
- Accepts PNG/JPG/WEBP, a ZIP of images, or a directory. Returns a ZIP containing PSDs, PNG previews, mask overlays and JSON report.

## Run

Google Colab: open `Manhwa_Cleaner.ipynb`, choose GPU if available, run the setup cell and then the processing cell. The notebook can use a public repository URL or a locally uploaded source ZIP. No access token is needed for public source.

Command line (Python 3.10+):

```bash
pip install -e .
manhwa-cleaner chapter.zip --language auto --sfx keep --backend auto --output output
```

For artwork inpainting, install PyTorch separately or install optional support with `pip install -e '.[lama]'`. Colab usually includes PyTorch. The first call downloads the selected OCR models and, when needed, the Big-LaMa TorchScript checkpoint. `--backend lama` explicitly requires that model; `--backend auto` tries LaMa and reports a warning if it falls back to OpenCV. `--backend opencv` requires no LaMa checkpoint. A trusted local checkpoint may be specified via `LAMA_MODEL`.

```bash
manhwa-cleaner chapter.zip --language ko --sfx remove --backend lama
manhwa-cleaner chapter.zip --language en --sfx keep --backend opencv
```

OCR runs with ONNX Runtime CPU. Optional LaMa automatically uses CUDA when Torch detects it; otherwise CPU.

## Quality control

1. Open `page_0001_mask.png` and inspect the colored masks, particularly ST, SFX, bubble borders and stylized text.
2. Read the region IDs / categories in `report.json` and correct problematic detections using an override file. Keep uncertain SFX or manually add a missed ST polygon.
3. Re-run using `--override overrides.json`. Original input must be the same and configuration should be unchanged so region IDs remain stable.

Example override:

```json
{
  "page_0001": {
    "R0002": "st",
    "R0004": "sfx",
    "R0005": "keep",
    "add": [
      {"kind": "st", "polygon": [[12, 24], [85, 24], [85, 48], [12, 48]]}
    ]
  }
}
```

Allowed classes: `dialogue`, `st`, `sfx`, `keep`. Polygon coordinates are pixels in the original image.

## Important limitations

The classifier is heuristic: plain-background SFX, handwritten ST, low contrast text and decorative calligraphy may be missed or confused. Recognition cannot guarantee text detection. The conservative mask can retain fragments near outlines, and inpainting cannot recover the exact hidden artwork. This release is **not** a guarantee of perfect automatic cleaning. Complex speech bubbles, transparent windows and strongly textured scenes need real chapter benchmarking. The untouched RAW layer and editable patch layers are retained for manual revision.

## Tests

```bash
pip install -e '.[test]'
pytest -q
```

Unit tests use synthetic graphics, not manga pages. Actual model smoke testing is documented in `TESTING.md`. Model and dependency licenses are separate from this project's code.

## Dependencies / credits

- [RapidOCR](https://github.com/RapidAI/RapidOCR) — OCR; PP-OCR model families.
- [LaMa](https://github.com/advimman/lama) — inpainting method.
- [simple-lama-inpainting](https://github.com/enesmsahin/simple-lama-inpainting) — optional published TorchScript checkpoint; no checkpoint is bundled.
- [OpenCV](https://opencv.org/) and [psd-tools](https://github.com/psd-tools/psd-tools).

Only process images you are authorized to edit. Nothing is uploaded to an external OCR or inpainting API by the cleaner itself; models are downloaded on first use.
