import numpy as np
from PIL import Image, ImageDraw, ImageFont
from psd_tools import PSDImage
from manhwa_cleaner.config import Config
from manhwa_cleaner.detect import Region,windows,dedup
from manhwa_cleaner.clean import clean_image
from manhwa_cleaner.export import write_psd,export_segments
from manhwa_cleaner.masking import has_enclosure,classify

def quad(id,x0,y0,x1,y1,kind="unknown"):
    return Region(id,[[x0,y0],[x1,y0],[x1,y1],[x0,y1]],kind=kind)

def example():
    im=Image.new("RGB",(420,330),(118,166,204))
    d=ImageDraw.Draw(im)
    d.ellipse((18,15,400,155),fill="white",outline="black",width=4)
    blank=np.array(im)
    d.text((140,66),"HELLO",font_size=30,fill="black")
    d.text((48,205),"st text",font_size=15,fill="black")
    d.text((202,220),"BAM!",font_size=45,fill="black")
    rgb=np.array(im)
    return blank,rgb,[quad("R1",135,65,242,100,"dialogue"),quad("R2",45,205,100,226,"st"),quad("R3",200,219,326,270,"sfx")]

def test_dialogue_st_sfx_and_outline():
    blank,rgb,regions=example()
    assert has_enclosure(rgb,regions[0])
    clean,masks,_=clean_image(rgb,regions,Config(backend="opencv",sfx="keep"))
    glyphs=(rgb[:160]!=blank[:160]).any(axis=2)
    assert np.mean((clean[:160][glyphs]==blank[:160][glyphs]).all(axis=1))>.92
    assert np.array_equal(clean[:160][~glyphs],rgb[:160][~glyphs])
    assert masks["st"].any()
    assert not masks["sfx"].any()
    assert np.array_equal(clean[219:270,200:340],rgb[219:270,200:340])
    removed,masks,_=clean_image(rgb,regions,Config(backend="opencv",sfx="remove"))
    assert masks["sfx"].any()
    assert np.any(removed!=clean)

def test_psd_pixels_and_layers(tmp_path):
    _,rgb,regions=example()
    clean,masks,_=clean_image(rgb,regions,Config(backend="opencv",sfx="remove"))
    path=tmp_path/"test.psd"
    write_psd(path,rgb,clean,masks)
    psd=PSDImage.open(path)
    assert len(psd)==4
    assert "Original" in psd[0].name
    assert np.array_equal(np.array(psd.composite().convert("RGB")),clean)
    # Simulate hiding patch layers in Photoshop.
    for layer in psd[1:]:layer.visible=False
    assert np.array_equal(np.array(psd.composite(force=True).convert("RGB")),rgb)
    segments=export_segments(tmp_path,"page",rgb,clean,masks,150)
    assert [PSDImage.open(p).height for p in segments]==[150,150,30]

def test_gradient():
    H,W=160,320
    x=np.arange(W)[None,:]
    base=np.empty((H,W,3),np.uint8)
    for c,val in enumerate([50,120,210]):base[:,:,c]=np.minimum(255,val+x*.14)
    im=Image.fromarray(base)
    ImageDraw.Draw(im).text((100,52),"SYSTEM",font_size=24,fill="white")
    rgb=np.array(im)
    clean,masks,_=clean_image(rgb,[quad("R1",95,51,205,80,"dialogue")],Config(backend="opencv"))
    glyph=(rgb!=base).any(axis=2)
    assert np.mean(np.abs(clean[glyph].astype(float)-base[glyph]))<9
    assert np.array_equal(clean[~(masks["dialogue"]>0)],rgb[~(masks["dialogue"]>0)])

def test_windows_dedup():
    assert list(windows(2400,1400,200))==[(0,1400),(1000,2400)]
    assert len(dedup([quad("A",0,0,100,20),quad("B",1,1,100,20)]))==1

def test_no_rectangular_fallback():
    rgb=np.full((100,100,3),240,np.uint8)
    clean,masks,_=clean_image(rgb,[quad("R1",20,20,80,40)],Config(backend="opencv"))
    assert np.array_equal(clean,rgb)
    assert not any(m.any() for m in masks.values())

def test_auto_sfx_classification():
    blank,rgb,regions=example()
    for r in regions:r.kind="unknown"
    assert classify(rgb,regions[0],35)=="dialogue"
    assert classify(rgb,regions[1],35)=="st"
    assert classify(rgb,regions[2],35)=="sfx"
