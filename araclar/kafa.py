# Baş: açık lisanslı (CC0) MakeHuman tabanı, fotoğraftaki ölçü noktalarına TPS ile oturtulur
from mh import *;from ras import *
from scipy.interpolate import RBFInterpolator
import cv2
IMG=cv2.imread('/mnt/user-data/uploads/c8fa136b-image.png').astype(np.float32)
C=[ # (model x,y,z) -> (yakın plan X, satır, yan görünüş Z)
((0,9.12,.5),(0,629,686)),((0,8.9,1.28),(0,640,722)),((0,8.5,1.47),(0,655,729)),((0,8.15,1.52),(0,677,731)),((0,8.0,1.48),(0,684,727)),((0,7.62,1.7),(0,700,738)),((0,7.5,1.55),(0,706,729)),((0,7.33,1.54),(0,714,731)),((0,7.3,1.45),(0,717,726)),((0,7.22,1.49),(0,721,728)),((0,7.0,1.46),(0,738,729)),((0,6.9,1.35),(0,748,720)),((0,6.85,1.2),(0,748,709)),((0,6.75,.95),(0,745,700)),((0,6.2,.8),(0,770,698)),
((0,9.0,-.03),(0,634,664)),((0,8.8,-.3),(0,643,652)),((0,8.3,-.5),(0,667,644)),((0,7.8,-.42),(0,690,647)),((0,7.4,-.22),(0,707,652)),((0,6.9,-.22),(0,730,653)),
((.3,8.0,1.4),(14.7,684.5,721)),((.44,7.98,1.33),(23,685,716)),((.16,7.97,1.4),(7.5,687,723)),((.35,8.15,1.42),(17,677,726)),((.15,7.58,1.47),(10,703,725)),((.24,7.28,1.32),(13,717,718)),((.55,7.8,1.15),(28,697,707)),
((.8,8.09,.42),(38,680,675)),((.73,7.57,.5),(33.5,707,682)),((.85,7.95,.3),(41,688,668)),((.72,7.85,.55),(34.5,693,684)),((.73,8.3,.4),(35.5,665,678)),((.71,8.6,.4),(35.5,650,680)),((.55,8.9,.45),(27,638,682)),((.38,9.04,.5),(17,632,684)),((.6,8.4,1.1),(31,660,712)),((.6,8.4,-.1),(30,662,656)),((.6,7.4,.7),(32,713,691)),((.47,7.1,.85),(28,727,700)),((.3,6.95,1.1),(20,740,711)),((.55,6.95,.3),(26,732,676)),((.6,6.7,.2),(26,752,675))]
src=[];dst=[]
for a,b in C:
    src.append(a);dst.append(b)
    if a[0]:src.append((-a[0],a[1],a[2]));dst.append((-b[0],b[1],b[2]))
V,VT,F,FT,G=man()
W=RBFInterpolator(np.array(src,float),np.array(dst,float),kernel='thin_plate_spline',smoothing=.0005)
def cull(V,T,parts=None):
    """dışarıdan görünmeyen üçgenleri atar"""
    ok=np.zeros(len(T),bool)
    for k in range(26):
        y=1-2*(k+.5)/26;r=np.sqrt(1-y*y);p=k*2.39996;d=np.array([r*np.cos(p),y,r*np.sin(p)]);u=np.cross(d,[0,1,.01]);u/=np.linalg.norm(u);v=np.cross(d,u)
        P=np.stack([V@u,V@v,V@d],1);lo=P.min(0);s=700/(P.max(0)-lo)[:2].max();P[:,:2]=(P[:,:2]-lo[:2])*s;t,_,_=raster(P,T,700,700);ok[np.unique(t[t>=0])]=True
    v=np.zeros(len(V),bool);v[T[ok].ravel()]=True
    return v[T].all(1)
def head():
    ve=np.isin(G,['body','helper-l-eye','helper-r-eye']);f=F[ve];ft=FT[ve]
    m=(V[f][:,:,1].min(1)>6.62)&(np.abs(V[f][:,:,0]).max(1)<1.0);f=f[m];ft=ft[m]
    T=np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]]);Tt=np.vstack([ft[:,[0,1,2]],ft[:,[0,2,3]]])
    k=cull(V,T);T=T[k];Tt=Tt[k]
    # uv dikişlerinde köşe çoğalt
    key={};P=[];U=[];O=[];TT=np.zeros_like(T)
    for i in range(len(T)):
        for j in range(3):
            q=(T[i,j],Tt[i,j])
            if q not in key:key[q]=len(O);O.append(T[i,j])
            TT[i,j]=key[q]
    O=np.array(O);P=W(V[O]);N0=normals(np.vstack([W(V[np.unique(T)])]),np.searchsorted(np.unique(T),T));N=-N0[np.searchsorted(np.unique(T),O)];u,Tq=np.unique(T,return_inverse=True);Tq=Tq.reshape(-1,3);M=-N0.copy()
    for _ in range(4):
        A=M*1.;[np.add.at(A,Tq[:,i],M[Tq[:,j]]) for i in range(3) for j in range(3) if i!=j];M=A/np.maximum(1e-9,np.linalg.norm(A,axis=1,keepdims=True))
    M=M[np.searchsorted(u,O)]
    return P,N,TT,V[O],M,np.array([VT[q[1]] for q in key])
rowS=lambda r:np.interp(r,[600,629,655,680,701,717,749,790],[596,625,650,675,699,714,740,781])
rowL=lambda r:np.interp(r,[600,629,655,680,701,717,749,790],[599,628,653,677,700,715,742,783])
rowB=lambda r:np.interp(r,[600,629,680,707,790],[597,626,677,705,788])
def samp(x,y):
    x=np.asarray(x,np.float32).ravel();y=np.asarray(y,np.float32).ravel();n=len(x);h=-(-n//2048);q=lambda a:np.pad(a,(0,h*2048-n)).reshape(h,2048)
    return cv2.remap(IMG,q(x),q(y),cv2.INTER_CUBIC,borderMode=cv2.BORDER_REPLICATE).reshape(-1,3)[:n]
def headcolor(P,N):
    X,r,Z=P.T;n=N.copy();n[:,1]*=.35;n/=np.maximum(1e-9,np.linalg.norm(n,axis=1,keepdims=True))
    # N: (x sağa, satır aşağı, z öne)
    face=np.clip((Z-702)/10,0,1)
    w=[np.clip(n[:,2],0,1)**3*(1+3*face)*1.0*np.clip((36-np.abs(X))/4,0,1),np.clip(-n[:,0],0,1)**3,np.clip(n[:,0],0,1)**3,np.clip(-n[:,2],0,1)**3+1e-5]
    c=[samp(142+X,r),samp(Z,rowS(r)),samp(1839-Z,rowL(r)),samp(916-X,rowB(r))]
    for k in range(4): # beyaz zemine taşan örnekleri kullanma
        w[k]=(w[k]+(2e-3*face if k==0 else 0))*(c[k].min(1)<(205 if k else 251))
    w=np.array(w);s=w.sum(0);return (np.array(c)*w[...,None]).sum(0)/np.maximum(s,1e-9)[:,None],s
if __name__=='__main__':
    P,_,T,_,N,_=head();print(len(P),len(T),P.min(0),P.max(0))
    col,s=headcolor(P,N);out=[]
    for a in(0,45,90,180,-90,-45):
        t=np.radians(a);S=5;Zc=P[:,2]-690;x=P[:,0]*np.cos(t)-Zc*np.sin(t)*1;z=P[:,0]*np.sin(t)+Zc*np.cos(t)
        Q=np.stack([300+x*S,(P[:,1]-620)*S,z],1);i,b,_=raster(Q,T,600,700)
        p=(P[T[i]]*b[...,None]).sum(2);n=(N[T[i]]*b[...,None]).sum(2);n/=np.maximum(1e-9,np.linalg.norm(n,axis=2,keepdims=True))
        im,_=headcolor(p.reshape(-1,3),n.reshape(-1,3));im=im.reshape(700,600,3);im[i<0]=255;out.append(np.clip(im,0,255))
    cv2.imwrite('h2.png',np.vstack([np.hstack(out[:3]),np.hstack(out[3:])]))
