from dataclasses import dataclass
from typing import Literal

@dataclass(slots=True)
class Config:
    language: Literal["ko", "en", "auto"] = "auto"
    sfx: Literal["keep", "remove"] = "keep"
    backend: Literal["auto", "lama", "opencv"] = "auto"
    tile_height: int = 1408
    overlap: int = 256
    detect_scales: tuple[float, ...] = (1.0, 1.5)
    confidence: float = 0.30
    mask_expand: int = 2
    psd_height: int = 24000
    recognize: bool = True

    def __post_init__(self):
        if self.language not in {"ko", "en", "auto"} or self.sfx not in {"keep", "remove"} or self.backend not in {"auto", "lama", "opencv"}:
            raise ValueError("Invalid language, SFX or backend.")
        if self.tile_height <= self.overlap or self.overlap < 0:
            raise ValueError("Tile height must exceed overlap.")
        if not 100 <= self.psd_height <= 30000:
            raise ValueError("PSD height must be 100–30000 pixels.")
        if not 0 <= self.mask_expand <= 12:
            raise ValueError("Mask expand must be 0–12 pixels.")
        if not 0 <= self.confidence <= 1 or not self.detect_scales or not all(s > 0 for s in self.detect_scales):
            raise ValueError("Invalid OCR parameters.")
