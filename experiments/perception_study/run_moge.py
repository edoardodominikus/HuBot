"""MoGe-2 on saved overhead frames, offline. Saves z-depth (model units) per frame. No cameras, no motors."""
import sys,glob,time,json,os,numpy as np,cv2,torch
from moge.model.v2 import MoGeModel
S=sys.argv[1]; fs=sorted(glob.glob("outputs/integration/combined_1713/frames/*/rgb.png"))[-200:][::20]
K=np.array(json.load(open("outputs/integration/d435i_factory_20261214.json"))["rgb_K"]); fov=float(np.degrees(2*np.arctan(640/K[0,0])))
models={"vits":glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--Ruicheng--moge-2-vits-normal/snapshots/*/model.pt"))[0],"vitl":S+"/vitl/model.pt"}
tot=len(models)*len(fs); n=0
for name,p in models.items():
    m=MoGeModel.from_pretrained(p).cuda().eval(); out={}; T=[]
    for f in fs:
        n+=1; print(f"progress {n}/{tot}",flush=True)
        x=torch.tensor(cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB)/255.,dtype=torch.float32).permute(2,0,1).cuda()
        torch.cuda.synchronize(); t=time.time(); r=m.infer(x,fov_x=fov,resolution_level=9); torch.cuda.synchronize(); T.append(time.time()-t)
        out[f.split("/")[-2]]=r["depth"].float().cpu().numpy()
    np.savez_compressed(f"{S}/{name}.npz",**out); print(name,"ms per frame",np.round(np.array(T)*1000).tolist(),"peak GB",torch.cuda.max_memory_allocated()/1e9)
    del m; torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
