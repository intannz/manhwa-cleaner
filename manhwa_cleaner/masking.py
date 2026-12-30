"""Conservative ink masks rather than destructive rectangular OCR masks."""
import cv2
import numpy as np

def ellipse(n):
    n=max(1,int(n)); n+=1-n%2
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(n,n))

def roi_for(rgb,region):
    x0,y0,x1,y1=region.bounds
    line_h=max(5,min(x1-x0,y1-y0))
    pad=max(8,min(44,round(line_h*.45)))
    H,W=rgb.shape[:2]
    x0,y0=max(0,x0-pad),max(0,y0-pad)
    x1,y1=min(W,x1+pad),min(H,y1+pad)
    crop=rgb[y0:y1,x0:x1]
    poly=np.round(np.asarray(region.polygon)-[x0,y0]).astype(np.int32)
    inside=np.zeros(crop.shape[:2],np.uint8)
    cv2.fillConvexPoly(inside,cv2.convexHull(poly),255)
    return (x0,y0,x1,y1),crop,inside,line_h

def context(crop,inside,h):
    # The annulus is sampled outside text, never from glyph interiors.
    ann=(cv2.dilate(inside,ellipse(max(7,h*.8)))>0)&(cv2.dilate(inside,ellipse(5))==0)
    colors=crop[ann]
    if len(colors)<12:return "art",None,None
    bg=np.median(colors,axis=0)
    error=np.linalg.norm(colors.astype(float)-bg,axis=1)
    stable=float(np.percentile(error,75))
    # A smoothly varying background is fitted by robust affine RGB regression.
    yy,xx=np.indices(inside.shape)
    A=np.stack([np.ones_like(xx),xx/max(1,inside.shape[1]),yy/max(1,inside.shape[0])],axis=-1)
    X=A[ann]; Y=colors.astype(float)
    keep=np.ones(len(Y),bool)
    for _ in range(3):
        coef=np.linalg.lstsq(X[keep],Y[keep],rcond=None)[0]
        err=np.linalg.norm(X@coef-Y,axis=1)
        keep=err<=np.percentile(err,75)+1
        if keep.sum()<12:break
    if np.percentile(err,70)<18:
        plane=np.clip(A@coef,0,255)
        if stable<20 and np.max(np.ptp(plane,axis=(0,1)))<7:
            return "flat",bg,ann
        return "gradient",plane.astype(np.uint8),ann
    if stable<20:return "flat",bg,ann
    return "art",None,ann

def enclosure_contour(rgb,region):
    """Find a local closed contour containing text, in full-image coordinates."""
    H,W=rgb.shape[:2]
    x0,y0,x1,y1=region.bounds
    cx,cy=(x0+x1)/2,(y0+y1)/2
    margin=max(45, min(420, int(max(x1-x0,y1-y0)*2.2)))
    left,top=max(0,x0-margin),max(0,y0-margin)
    crop=rgb[top:min(H,y1+margin),left:min(W,x1+margin)]
    if crop.size==0:return None
    gray=cv2.cvtColor(crop,cv2.COLOR_RGB2GRAY)
    edges=cv2.Canny(gray,55,140)
    edges=cv2.morphologyEx(edges,cv2.MORPH_CLOSE,ellipse(3))
    contours,_=cv2.findContours(edges,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    text_area=max(1,(x1-x0)*(y1-y0))
    for c in contours:
        area=cv2.contourArea(c)
        if not 1.7*text_area < area < 60*text_area:continue
        if cv2.pointPolygonTest(c,(float(cx-left),float(cy-top)),False)<0:continue
        x,y,w,h=cv2.boundingRect(c)
        if x<=0 or y<=0 or x+w>=crop.shape[1] or y+h>=crop.shape[0]:continue
        if w < x1-x0 or h < y1-y0:continue
        if area/(w*h)>.35:
            return c + np.array([[[left,top]]],dtype=np.int32)
    return None

def has_enclosure(rgb,region):
    return enclosure_contour(rgb,region) is not None

def classify(rgb,region, line_scale=None):
    if region.kind!="unknown":return region.kind
    _,crop,inside,h=roi_for(rgb,region)
    mode,bg,_=context(crop,inside,h)
    x0,y0,x1,y1=region.bounds
    line_h=y1-y0
    # Strongly uniform background / system window -> dialog. Small exterior
    # text defaults to ST. Large or rotated expressive text is likely SFX.
    if mode in {"flat","gradient"} and has_enclosure(rgb,region):
        return "dialogue"
    p=np.asarray(region.polygon)
    v=p[1]-p[0]
    angle=abs(np.degrees(np.arctan2(v[1],v[0])))
    angle=min(angle,180-angle)
    median=line_scale or max(14,rgb.shape[1]*.025)
    if line_h <= max(12,median*.82):
        return "st"
    if line_h >= max(24,median*1.35) or (angle>25 and line_h>=median*1.20):
        return "sfx"
    if mode in {"flat","gradient"}:return "dialogue"
    # Ambiguous exterior lettering is cleaned as ST by default and reported.
    region.note=(region.note+"; " if region.note else "")+"Ambiguous exterior text: ST default; inspect preview"
    return "st"

def make_mask(rgb,region,expand=2):
    coords,crop,inside,h=roi_for(rgb,region)
    if crop.size==0:return coords,np.zeros(inside.shape,np.uint8),"art",None
    mode,bg,ann=context(crop,inside,h)
    permitted=cv2.dilate(inside,ellipse(max(3,2*expand+1)))
    rgbf=crop.astype(np.float32)
    if mode in {"flat","gradient"}:
        delta=np.linalg.norm(rgbf-np.asarray(bg,dtype=np.float32),axis=2)
        samples=delta[ann] if ann is not None else np.array([0.])
        threshold=max(13.,min(37.,float(np.percentile(samples,65))+8))
        raw=(delta>threshold).astype(np.uint8)*255
    else:
        # Multi-polarity, multichannel morphological contrast catches both
        # dark and light glyphs, even on colored backgrounds.
        k=ellipse(max(5,min(25,h*.55)))
        black=cv2.morphologyEx(crop,cv2.MORPH_BLACKHAT,k).max(axis=2)
        white=cv2.morphologyEx(crop,cv2.MORPH_TOPHAT,k).max(axis=2)
        contrast=np.maximum(black,white)
        vals=contrast[inside>0]
        threshold=max(19,min(65,float(np.percentile(vals,70))*.65)) if len(vals) else 25
        raw=(contrast>threshold).astype(np.uint8)*255
    # Keep only components that are supported inside the OCR quadrilateral.
    # Reaching the ROI rim or extending far outside the detection is guarded:
    # these are often speech-bubble outlines, panel edges, or speed lines.
    count,labels,stats,_=cv2.connectedComponentsWithStats(raw,8)
    keep=np.zeros_like(inside)
    H,W=inside.shape
    for i in range(1,count):
        x,y,w,hh,area=stats[i]
        if area<2:continue
        component=labels==i
        hits=int(np.count_nonzero(component&(inside>0)))
        if hits==0 or hits/area<.45:continue
        if x==0 or y==0 or x+w>=W or y+hh>=H:
            if hits/area<.85:continue
        if max(w,hh)>max(inside.shape)*.88 and min(w,hh)<4:continue
        keep[component&(permitted>0)]=255
    if expand>0 and keep.any():
        keep=cv2.dilate(keep,ellipse(2*expand+1))
        keep=cv2.bitwise_and(keep,permitted)
    # Explicitly guard a narrow band around a detected bubble/window.
    # If text touches the outline, prefer leaving a residual over removing
    # the outline; the report/preview allows manual review.
    contour=enclosure_contour(rgb,region)
    if contour is not None:
        x0,y0,_,_=coords
        guard=np.zeros_like(inside)
        local=contour-np.array([[[x0,y0]]],dtype=np.int32)
        cv2.polylines(guard,[local],True,255,max(3,expand*2+1))
        keep[guard>0]=0
    # Do not silently replace a failed segmentation with its entire rectangle.
    return coords,keep,mode,bg
