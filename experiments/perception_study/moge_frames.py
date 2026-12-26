"""MoGe-2 large on a list of saved RGB frames (offline). Saves camera z maps keyed by frame folder name."""
import os,sys,json,numpy as np,cv2,torch
from moge.model.v2 import MoGeModel
lst,out=sys.argv[1],sys.argv[2]; fs=[l.strip() for l in open(lst) if l.strip()]
off=int(os.environ.get("PROG_OFF",0)); tot=int(os.environ.get("PROG_TOT",len(fs)))
K=json.load(open("outputs/integration/d435i_factory_20261214.json"))["rgb_K"]; fov=float(np.degrees(2*np.arctan(640/K[0][0])))
m=MoGeModel.from_pretrained("/mnt/linux-data/edoardo/models/moge/moge-2-vitl-normal.pt").cuda().eval(); res={}
for i,f in enumerate(fs):
    print(f"progress {off+i+1}/{tot}",flush=True)
    x=torch.tensor(cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB)/255.,dtype=torch.float32).permute(2,0,1).cuda()
    res[f.split("/")[-2]]=m.infer(x,fov_x=fov,resolution_level=9)["depth"].float().cpu().numpy().astype(np.float16)
np.savez_compressed(out,**res); del m; torch.cuda.empty_cache()
