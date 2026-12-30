"""Optional TorchScript Big-LaMa adapter. Model weights are not bundled."""
import os
from pathlib import Path
import numpy as np

MODEL_URL="https://github.com/enesmsahin/simple-lama-inpainting/releases/download/v0.1.0/big-lama.pt"

class Lama:
    def __init__(self):
        import torch
        self.torch=torch
        self.device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
        specified=os.getenv("LAMA_MODEL")
        if specified:
            path=Path(specified)
            if not path.is_file():raise FileNotFoundError(path)
        else:
            path=Path(torch.hub.get_dir())/"checkpoints"/"big-lama.pt"
            path.parent.mkdir(parents=True,exist_ok=True)
            if not path.exists():
                tmp=path.with_suffix(".download")
                try:
                    torch.hub.download_url_to_file(MODEL_URL,str(tmp))
                    tmp.replace(path)
                finally:
                    tmp.unlink(missing_ok=True)
        # Only load trusted TorchScript weights.
        self.model=torch.jit.load(str(path),map_location=self.device).eval()

    def __call__(self,rgb,mask):
        torch=self.torch
        h,w=rgb.shape[:2]
        pad_h,pad_w=(-h)%8,(-w)%8
        image=np.pad(rgb,((0,pad_h),(0,pad_w),(0,0)),mode="edge")
        mask=np.pad(mask,((0,pad_h),(0,pad_w)),mode="constant")
        a=torch.from_numpy(np.ascontiguousarray(image.transpose(2,0,1))).float()[None].to(self.device)/255
        b=torch.from_numpy(np.ascontiguousarray(mask>0)).float()[None,None].to(self.device)
        with torch.inference_mode():
            out=self.model(a,b)
        return np.clip(out[0,:,:h,:w].permute(1,2,0).cpu().numpy()*255,0,255).astype(np.uint8)
