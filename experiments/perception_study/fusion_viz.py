import sys,numpy as np,cv2,matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
d=np.load(sys.argv[1]); f=open(sys.argv[1]+".frame").read().strip(); out=sys.argv[2]
ink,sub,bg="#0b0b0b","#52514e","#fcfcfb"
cm=LinearSegmentedColormap.from_list("b",["#f4f8fd","#cde2fb","#86b6ef","#2a78d6","#184f95","#0d366b"]); cm.set_bad("#d9d8d4")
x0,x1,y0,y1=760,1010,130,410
P=[("Photo",None),("Wall model (truth)",d["tz"]),("RGB-D camera",d["D435i"]),("MoGe-2",d["MoGe-2"]),("Fused (flat areas)",d["flat s32"])]
plt.rcParams.update({"font.family":"DejaVu Sans","text.color":ink})
fig,ax=plt.subplots(1,5,figsize=(17,6.4),facecolor=bg); plt.subplots_adjust(left=.02,right=.92,top=.8,bottom=.04,wspace=.05)
img=cv2.cvtColor(cv2.imread(f),cv2.COLOR_BGR2RGB)
for a,(n,m) in zip(ax,P):
    a.set_title(n,loc="left",fontsize=13,fontweight="bold"); a.axis("off")
    if m is None: a.imshow(img[y0:y1,x0:x1])
    else: im=a.imshow(np.clip(m[y0:y1,x0:x1],-2,32),cmap=cm,vmin=0,vmax=30,interpolation="nearest")
cax=fig.add_axes([.93,.2,.01,.5]); cb=fig.colorbar(im,cax=cax); cb.outline.set_visible(False); cb.set_ticks([0,14,28]); cb.set_ticklabels(["0 paper","14 one tile","28 two tiles"],fontsize=9); cax.set_title("mm",fontsize=10,color=sub)
fig.text(.02,.93,"Fusion: shape from MoGe-2, height from the RGB-D camera",fontsize=18,fontweight="bold")
fig.text(.02,.87,"Same saved frame (14 December), right wall. The fused map keeps sharp tile edges and the RGB-D camera's height level.",fontsize=12,color=sub)
fig.savefig(out,dpi=105,facecolor=bg)
