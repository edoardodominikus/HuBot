"""RGB-D and MoGe-2 height maps of one saved frame, plus the height along the tile wall."""
import sys,contextlib,io
S=sys.argv[1]; O=sys.argv[2]
with contextlib.redirect_stdout(io.StringIO()): exec(open(O+"/score.py").read())
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.ndimage import distance_transform_edt
f=names[-1]; H_,W_=720,1280; V,U=np.mgrid[:H_,:W_]; allp=np.c_[U.ravel(),V.ravel()]
xy0=c.s.plane(allp.astype(float),0.)[:,:2].reshape(H_,W_,2); table=(abs(xy0)<262).all(2)
def d435_map(f):
    z=cv2.imread(D+f+"/depth.png",-1).astype(float)*c.scale; j,i=np.nonzero(z); q=np.c_[i,j,np.ones(len(i))]@np.linalg.inv(c.K).T*z[j,i][:,None]@c.R.T+c.t
    q=q[q[:,2]>0]; px=q@K.T; u,v=np.rint(px[:,:2]/px[:,2:]).astype(int).T; h=((q-tt)@Rm)[:,2]; ok=(u>=0)&(u<W_)&(v>=0)&(v<H_); m=np.full((H_,W_),np.nan)
    o=np.argsort(-q[ok,2]); m[v[ok][o],u[ok][o]]=h[ok][o]   # nearest surface wins
    d,(a,b)=distance_transform_edt(np.isnan(m),return_indices=True); m=m[a,b]; m[d>3]=np.nan; return m   # only fills splat gaps
def moge_map(f,Z):
    z=Z[f].astype(float); a=med(z,r); k=np.isfinite(a); q=np.polyfit(a[k],dpaper[k],1); w=np.linalg.lstsq(basis(G[k]),height(r,np.polyval(q,a))[k],rcond=None)[0]
    h=height(allp,np.polyval(q,z.ravel())); return (h-basis(xy0.reshape(-1,2))@w).reshape(H_,W_)
Z=np.load(S+"/vitl.npz"); A,B=d435_map(f),moge_map(f,Z)
line=np.array(wall,float); s=np.r_[0,np.cumsum(np.linalg.norm(np.diff(line,axis=0),axis=1))]; t=np.linspace(0,s[-1],120); L=np.c_[np.interp(t,s,line[:,0]),np.interp(t,s,line[:,1])]
X=np.array([c.s.plane([list(p)],28.)[0][:2] for p in L]); dist_mm=np.linalg.norm(X-X[0],axis=1)
def prof(m): return np.array([np.nanmedian(m[int(round(v))-2:int(round(v))+3,int(round(u))-2:int(round(u))+3]) for u,v in L])
pa=np.array([prof(d435_map(n)) for n in names]); pb=np.array([prof(moge_map(n,Z)) for n in names])
print("wall mean",np.nanmean(pa).round(1),np.nanmean(pb).round(1),"loose",[round(float(np.nanmedian(m[v-2:v+3,u-2:u+3])),1) for m in (A,B) for u,v in loose])
ink,sub,bg="#0b0b0b","#52514e","#fcfcfb"; blue,orange="#2a78d6","#eb6834"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":11,"text.color":ink,"axes.labelcolor":sub,"xtick.color":sub,"ytick.color":sub})
cm=LinearSegmentedColormap.from_list("b",["#f4f8fd","#cde2fb","#86b6ef","#2a78d6","#184f95","#0d366b"]); cm.set_bad("#d9d8d4")
fig=plt.figure(figsize=(17,8.6),facecolor=bg); gs=fig.add_gridspec(2,3,height_ratios=[1,1],left=.05,right=.9,top=.84,bottom=.085,hspace=.24,wspace=.05)
x0,x1,y0,y1=430,1000,135,405
rgb=cv2.cvtColor(cv2.imread(D+f+"/rgb.png"),cv2.COLOR_BGR2RGB)
for k,(m,n) in enumerate(((None,"Photo"),(A,"RGB-D camera (D435i)"),(B,"MoGe-2 large, best correction"))):
    ax=fig.add_subplot(gs[0,k]); ax.set_title(n,loc="left",fontsize=13,fontweight="bold",color=ink); ax.set_xticks([]); ax.set_yticks([]); [p.set_visible(False) for p in ax.spines.values()]
    if m is None: ax.imshow(rgb)
    else: im=ax.imshow(np.where(table,m,np.nan),cmap=cm,vmin=0,vmax=30,interpolation="nearest")
    ax.plot(L[:,0],L[:,1],color=ink if m is None else "white",lw=1.5,ls=(0,(4,3)))
    ax.set_xlim(x0,x1); ax.set_ylim(y1,y0)
    if m is not None:
        for (u,v) in loose[:1]: ax.annotate(f"{np.nanmedian(m[v-2:v+3,u-2:u+3]):.0f} mm (true 14)",(u,v),(u-30,v+62),fontsize=11,color=ink,arrowprops=dict(arrowstyle="-",color=ink,lw=1),bbox=dict(fc=bg,ec="none",pad=2))
        u,v=wall[3]; ax.annotate(f"{np.nanmedian(m[v-2:v+3,u-2:u+3]):.0f} mm (true 28)",(u,v),(u-200,v+75),fontsize=11,color=ink,arrowprops=dict(arrowstyle="-",color=ink,lw=1),bbox=dict(fc=bg,ec="none",pad=2))
cax=fig.add_axes([.912,.535,.009,.27]); cb=fig.colorbar(im,cax=cax); cb.outline.set_visible(False); cb.set_ticks([0,14,28]); cb.set_ticklabels(["0 paper","14 one tile","28 two tiles"],fontsize=9); cax.set_title("mm",fontsize=10,color=sub)
ax=fig.add_subplot(gs[1,:]); [ax.spines[p].set_visible(False) for p in("top","right","left")]; ax.spines["bottom"].set_color("#c3c2b7"); ax.grid(axis="y",color="#e1e0d9",lw=.8); ax.set_axisbelow(True); ax.tick_params(length=0)
for y,n in((28,"True height, two tiles"),(14,"True height, one tile")): ax.axhline(y,color=sub,lw=1.2,ls=(0,(5,3))); ax.text(dist_mm[-1],y+.4,n,ha="right",va="bottom",color=sub,fontsize=10)
for p,col,n in((pa,blue,"RGB-D camera"),(pb,orange,"MoGe-2 large")):
    ax.fill_between(dist_mm,np.nanmin(p,0),np.nanmax(p,0),color=col,alpha=.15,lw=0); ax.plot(dist_mm,np.nanmean(p,0),color=col,lw=2,label=n)
ax.set_xlim(0,dist_mm[-1]); ax.set_ylim(0,34); ax.set_yticks([0,7,14,21,28]); ax.set_xlabel("Distance along the dashed line, from the far end of the wall to the near end (mm)"); ax.set_ylabel("Measured height (mm)")
ax.set_title("Height along the top of the two tile wall",loc="left",fontsize=13,fontweight="bold",color=ink); ax.legend(loc="lower left",frameon=False,ncol=2,fontsize=11); ax.text(.995,.03,"Line: average of 10 frames. Band: lowest to highest.",transform=ax.transAxes,ha="right",color=sub,fontsize=10)
fig.text(.05,.94,"Tile heights: RGB-D camera and MoGe-2",fontsize=19,fontweight="bold"); fig.text(.05,.905,"Same saved overhead frame, 14 December. Darker blue is higher. Grey is outside the table or has no reading.",fontsize=12,color=sub)
fig.savefig(sys.argv[2]+"/rgbd_vs_moge2.png",dpi=110,facecolor=bg)
