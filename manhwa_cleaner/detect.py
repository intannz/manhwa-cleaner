from dataclasses import dataclass, asdict
import cv2
import numpy as np
from .config import Config

@dataclass
class Region:
    id: str
    polygon: list[list[float]]
    confidence: float = 1.0
    text: str = ""
    kind: str = "unknown"
    note: str = ""
    @property
    def bounds(self):
        p = np.asarray(self.polygon)
        return int(np.floor(p[:,0].min())), int(np.floor(p[:,1].min())), int(np.ceil(p[:,0].max()))+1, int(np.ceil(p[:,1].max()))+1
    def json(self):
        return asdict(self)

def windows(height, size, overlap):
    step = size-overlap
    starts = list(range(0, max(1, height-size+1), step))
    last = max(0, height-size)
    if starts[-1] != last:
        starts.append(last)
    for start in starts:
        yield start, min(height, start+size)

def overlap(a,b):
    # Near-duplicate quadrilaterals from tile overlap / multiscale.
    pa,pb = np.asarray(a.polygon,np.float32),np.asarray(b.polygon,np.float32)
    pa,pb = cv2.convexHull(pa),cv2.convexHull(pb)
    area_a,area_b = cv2.contourArea(pa),cv2.contourArea(pb)
    inter,_ = cv2.intersectConvexConvex(pa,pb)
    return inter/max(1.,area_a+area_b-inter)

def dedup(regions):
    out=[]
    for r in sorted(regions,key=lambda r:-r.confidence):
        if not any(overlap(r,q) > .42 for q in out):
            out.append(r)
    out.sort(key=lambda r:(r.bounds[1],r.bounds[0]))
    for i,r in enumerate(out,1):
        r.id=f"R{i:04d}"
    return out

class RapidDetector:
    """Language-neutral text detection; recognition never filters detected text."""
    def __init__(self, cfg):
        from rapidocr import RapidOCR, EngineType, OCRVersion, ModelType, LangRec
        self.cfg=cfg
        self.engines={}
        languages= ["ko","en"] if cfg.language=="auto" else [cfg.language]
        for lang in languages:
            self.engines[lang] = RapidOCR(params={
                "Det.engine_type": EngineType.ONNXRUNTIME,
                "Det.ocr_version": OCRVersion.PPOCRV4,
                "Det.model_type": ModelType.MOBILE,
                "Det.box_thresh": cfg.confidence,
                "Rec.engine_type": EngineType.ONNXRUNTIME,
                "Rec.ocr_version": OCRVersion.PPOCRV5,
                "Rec.model_type": ModelType.MOBILE,
                "Rec.lang_type": LangRec.KOREAN if lang=="ko" else LangRec.EN,
            })
        self.detector=next(iter(self.engines.values()))

    def _recognize(self,rgb,region):
        x0,y0,x1,y1=region.bounds
        crop=rgb[max(0,y0):min(rgb.shape[0],y1),max(0,x0):min(rgb.shape[1],x1)]
        if crop.size==0:return ""
        candidates=[]
        for lang,engine in self.engines.items():
            try:
                result=engine(cv2.cvtColor(crop,cv2.COLOR_RGB2BGR),use_det=False,use_cls=False,use_rec=True)
                txts=getattr(result,"txts",None)
                scores=getattr(result,"scores",None)
                if txts and scores is not None:
                    t=str(txts[0]); s=float(scores[0])
                    if lang=="ko" and any("\uac00"<=c<="\ud7a3" for c in t):s+=.05
                    candidates.append((s,t))
            except Exception as exc:
                region.note=f"Recognition unavailable: {type(exc).__name__}"
        return max(candidates,default=(0.,""))[1]

    def detect(self,rgb):
        H,W=rgb.shape[:2]
        regions=[]
        for start,end in windows(H,self.cfg.tile_height,self.cfg.overlap):
            tile=rgb[start:end]
            for scale in self.cfg.detect_scales:
                work=cv2.resize(tile,None,fx=scale,fy=scale,interpolation=cv2.INTER_CUBIC) if scale!=1 else tile
                result=self.detector(cv2.cvtColor(work,cv2.COLOR_RGB2BGR),use_det=True,use_cls=False,use_rec=False)
                boxes=getattr(result,"boxes",None)
                if boxes is None:continue
                scores=getattr(result,"scores",None)
                for i,p in enumerate(boxes):
                    score=float(scores[i]) if scores is not None else 1.
                    if score<self.cfg.confidence:continue
                    p=np.asarray(p,dtype=float)/scale
                    p[:,1]+=start
                    p[:,0]=np.clip(p[:,0],0,W-1)
                    p[:,1]=np.clip(p[:,1],0,H-1)
                    if cv2.contourArea(p.astype(np.float32))<8:continue
                    regions.append(Region("",p.tolist(),score))
        result=dedup(regions)
        if self.cfg.recognize:
            for r in result:r.text=self._recognize(rgb,r)
        return result
