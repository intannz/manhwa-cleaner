from pathlib import Path
import cv2
import numpy as np
from PIL import Image
from psd_tools import PSDImage

def write_psd(path,original,cleaned,masks):
    h,w=original.shape[:2]
    if max(h,w)>30000:
        raise ValueError("PSD segment exceeds Photoshop 30,000-pixel PSD dimension limit")
    psd=PSDImage.new("RGB",(w,h),depth=8)
    psd.create_pixel_layer(Image.fromarray(original),name="RAW • Original")
    # Each category is a sparse RGBA layer cropped to its active pixel bounds.
    # Original remains editable and can always be recovered by hiding patches.
    for kind,title in (("dialogue","Dialogue & windows"),("st","Small text (ST)"),("sfx","Sound effects (SFX)")):
        mask=masks[kind]
        yy,xx=np.where(mask>0)
        if not len(xx):continue
        x0,x1,y0,y1=int(xx.min()),int(xx.max())+1,int(yy.min()),int(yy.max())+1
        rgba=np.dstack([cleaned[y0:y1,x0:x1],mask[y0:y1,x0:x1]])
        psd.create_pixel_layer(Image.fromarray(rgba,"RGBA"),name=f"CL • {title}",top=y0,left=x0)
    psd.save(str(path))

def export_segments(outdir,stem,original,cleaned,masks,max_height):
    result=[]
    h=original.shape[0]
    for i,start in enumerate(range(0,h,max_height),1):
        end=min(h,start+max_height)
        suffix=f"_{i:03d}" if h>max_height else ""
        path=Path(outdir)/f"{stem}{suffix}.psd"
        write_psd(path,original[start:end],cleaned[start:end],{k:v[start:end] for k,v in masks.items()})
        result.append(path)
    return result

def overlay(rgb,regions,masks):
    output=rgb.copy()
    combined=np.zeros(rgb.shape[:2],bool)
    colors={"dialogue":(31,181,255),"st":(0,225,130),"sfx":(255,90,80),"keep":(160,160,160)}
    for k,mask in masks.items():
        active=mask>0
        c=np.asarray(colors[k],dtype=float)
        output[active]=(output[active].astype(float)*.5+c*.5).astype(np.uint8)
        combined|=active
    for r in regions:
        p=np.round(r.polygon).astype(np.int32)
        color=colors.get(r.kind,(255,200,0))
        cv2.polylines(output,[p],True,color,1)
        x,y,_,_=r.bounds
        cv2.putText(output,r.id+" "+r.kind,(max(0,x),max(12,y-3)),cv2.FONT_HERSHEY_SIMPLEX,.38,color,1,cv2.LINE_AA)
    return output
