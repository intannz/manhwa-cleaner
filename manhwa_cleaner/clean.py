import warnings
import cv2
import numpy as np
from .masking import make_mask,classify
from .config import Config

class Inpainter:
    def __init__(self,backend):
        self.backend=backend
        self.lama=None
        self.failed=False
        self.used=set()
    def artwork(self,crop,mask):
        if self.backend!="opencv" and not self.failed:
            try:
                if self.lama is None:
                    from .lama import Lama
                    self.lama=Lama()
                out=self.lama(crop,mask)
                if out.shape!=crop.shape:
                    raise ValueError("LaMa output size differs from source crop")
                self.used.add("lama")
                return out
            except Exception as exc:
                if self.backend=="lama":
                    raise RuntimeError("LaMa unavailable or failed; install optional dependencies and model.") from exc
                self.failed=True
                warnings.warn(f"LaMa unavailable; OpenCV fallback: {exc}")
        self.used.add("opencv")
        return cv2.inpaint(crop,mask,3,cv2.INPAINT_TELEA)

def clean_image(rgb,regions,cfg=None,inpainter=None):
    cfg=cfg or Config()
    inpainter=inpainter or Inpainter(cfg.backend)
    output=rgb.copy()
    masks={k:np.zeros(rgb.shape[:2],np.uint8) for k in ("dialogue","st","sfx")}
    if regions:
        # Scale is measured from the lower-middle detection sizes.
        heights=[r.bounds[3]-r.bounds[1] for r in regions]
        line_scale=float(np.percentile(heights,40))
    else:line_scale=None
    for r in regions:
        kind=classify(rgb,r,line_scale)
        r.kind=kind
        if kind=="keep" or (kind=="sfx" and cfg.sfx=="keep"):continue
        if kind not in masks:raise ValueError(f"Unknown region class {kind}")
        (x0,y0,x1,y1),mask,mode,bg=make_mask(rgb,r,cfg.mask_expand)
        if not mask.any():
            r.note=(r.note+"; " if r.note else "")+"No ink mask; inspect and correct manually"
            continue
        valid=mask>0
        # Keep crop context on the untouched original when estimating fill.
        crop=output[y0:y1,x0:x1]
        if mode=="flat":
            fill=np.broadcast_to(np.asarray(bg,dtype=np.uint8),crop.shape)
            inpainter.used.add("flat")
        elif mode=="gradient":
            fill=bg
            inpainter.used.add("gradient")
        else:
            # Give the inpainting model extra surrounding artwork, even
            # when the detected glyph is tiny. Never copy unmasked synthesis.
            H,W=rgb.shape[:2]
            l,t=max(0,x0-80),max(0,y0-80)
            rr,b=min(W,x1+80),min(H,y1+80)
            larger=output[t:b,l:rr]
            larger_mask=np.zeros(larger.shape[:2],np.uint8)
            larger_mask[y0-t:y1-t,x0-l:x1-l]=mask
            filled=inpainter.artwork(larger,larger_mask)
            fill=filled[y0-t:y1-t,x0-l:x1-l]
        # Only masked pixels are written; everything else stays byte-identical.
        crop[valid]=fill[valid]
        masks[kind][y0:y1,x0:x1]|=mask
    return output,masks,sorted(inpainter.used)
