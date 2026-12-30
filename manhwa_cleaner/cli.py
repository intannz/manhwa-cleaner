import argparse
import json
from pathlib import Path
import re
import tempfile
import zipfile
import numpy as np
from PIL import Image,ImageOps
from .config import Config
from .detect import RapidDetector,Region
from .clean import clean_image,Inpainter
from .export import export_segments,overlay

EXT={".png",".jpg",".jpeg",".webp"}
def natural(s):
    return [int(t) if t.isdigit() else t.casefold() for t in re.split(r"(\d+)",str(s))]
def input_images(source,temp):
    source=Path(source)
    if source.is_dir():
        return sorted((p for p in source.rglob("*") if p.is_file() and p.suffix.lower() in EXT),key=natural)
    if source.suffix.lower()==".zip":
        paths=[]
        with zipfile.ZipFile(source) as z:
            members=sorted([i for i in z.infolist() if not i.is_dir() and Path(i.filename).suffix.lower() in EXT],key=lambda i:natural(i.filename))
            for i,m in enumerate(members,1):
                # Never extract arbitrary archive paths or symlinks.
                p=Path(temp)/f"{i:04d}_{Path(m.filename).name}"
                with z.open(m) as src,p.open("wb") as dst:
                    import shutil
                    shutil.copyfileobj(src,dst)
                paths.append(p)
        return paths
    if source.suffix.lower() in EXT:return [source]
    raise ValueError("Input must be a JPG/PNG/WEBP image, ZIP, or directory.")

def run(source,out_dir,cfg,override=None):
    out=Path(out_dir); out.mkdir(parents=True,exist_ok=True)
    override_data=json.loads(Path(override).read_text(encoding="utf8")) if override else {}
    detector=RapidDetector(cfg)
    inpainter=Inpainter(cfg.backend)
    report={"language":cfg.language,"sfx":cfg.sfx,"backend":cfg.backend,"pages":[]}
    with tempfile.TemporaryDirectory() as temp:
        paths=input_images(source,temp)
        if not paths:raise ValueError("No supported images found.")
        for no,path in enumerate(paths,1):
            stem=f"page_{no:04d}"
            print(f"[{no}/{len(paths)}] {path.name}",flush=True)
            with Image.open(path) as im:
                rgb=np.asarray(ImageOps.exif_transpose(im).convert("RGB")).copy()
            regions=detector.detect(rgb)
            overrides=override_data.get(stem,{})
            for r in regions:
                if r.id in overrides:r.kind=overrides[r.id]
            # Add manual polygon detections to repair missed handwriting.
            for i,item in enumerate(overrides.get("add",[]),1):
                regions.append(Region(f"M{i:04d}",item["polygon"],kind=item.get("kind","st")))
            inpainter.used.clear()
            cleaned,masks,used=clean_image(rgb,regions,cfg,inpainter)
            files=export_segments(out,stem,rgb,cleaned,masks,cfg.psd_height)
            Image.fromarray(cleaned).save(out/f"{stem}_preview.png")
            Image.fromarray(overlay(rgb,regions,masks)).save(out/f"{stem}_mask.png")
            report["pages"].append({"page":stem,"input":path.name,"dimensions":[rgb.shape[1],rgb.shape[0]],"methods":used,
                "regions":[r.json() for r in regions],"psd":[p.name for p in files],
                "mask_pixels":{k:int(np.count_nonzero(m)) for k,m in masks.items()}})
            (out/"report.json").write_text(json.dumps(report,ensure_ascii=False,indent=2),encoding="utf8")
    bundle=out/"cleaned_psd.zip"
    with zipfile.ZipFile(bundle,"w",zipfile.ZIP_DEFLATED) as z:
        for page in report["pages"]:
            for file in page["psd"]+[page["page"]+"_preview.png",page["page"]+"_mask.png"]:
                z.write(out/file,file)
        z.write(out/"report.json","report.json")
    return bundle

def main():
    p=argparse.ArgumentParser(description="Clean Korean/English manhwa into editable layered PSDs.")
    p.add_argument("input");p.add_argument("--output",default="output")
    p.add_argument("--language",choices=["ko","en","auto"],default="auto")
    p.add_argument("--sfx",choices=["keep","remove"],default="keep")
    p.add_argument("--backend",choices=["auto","lama","opencv"],default="auto")
    p.add_argument("--override",help="JSON: per-page region ID → dialogue/st/sfx/keep, plus optional 'add' polygons")
    p.add_argument("--confidence",type=float,default=.30)
    p.add_argument("--expand",type=int,default=2)
    p.add_argument("--no-recognition",action="store_true")
    a=p.parse_args()
    cfg=Config(language=a.language,sfx=a.sfx,backend=a.backend,confidence=a.confidence,mask_expand=a.expand,recognize=not a.no_recognition)
    print(f"Saved: {run(a.input,a.output,cfg,a.override)}")
if __name__=="__main__":main()
