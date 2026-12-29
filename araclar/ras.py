import numpy as np
def raster(P,T,W,H,A=None):
    """P: n×3 (x,y piksel, z büyük=yakın); döner: üçgen no, barisentrik"""
    tid=-np.ones((H,W),int);zb=np.full((H,W),-1e18);bc=np.zeros((H,W,3))
    for i,t in enumerate(T):
        a,b,c=P[t];x0=max(0,int(np.ceil(min(a[0],b[0],c[0])-.5)));x1=min(W-1,int(np.floor(max(a[0],b[0],c[0])-.5)));y0=max(0,int(np.ceil(min(a[1],b[1],c[1])-.5)));y1=min(H-1,int(np.floor(max(a[1],b[1],c[1])-.5)))
        if x1<x0 or y1<y0:continue
        d=(b[1]-c[1])*(a[0]-c[0])+(c[0]-b[0])*(a[1]-c[1])
        if abs(d)<1e-12:continue
        X,Y=np.meshgrid(np.arange(x0,x1+1)+.5,np.arange(y0,y1+1)+.5)
        u=((b[1]-c[1])*(X-c[0])+(c[0]-b[0])*(Y-c[1]))/d;v=((c[1]-a[1])*(X-c[0])+(a[0]-c[0])*(Y-c[1]))/d;w=1-u-v
        z=u*a[2]+v*b[2]+w*c[2];s=(slice(y0,y1+1),slice(x0,x1+1));m=(u>=-1e-6)&(v>=-1e-6)&(w>=-1e-6)&(z>zb[s])
        zb[s][m]=z[m];tid[s][m]=i;bc[s][m]=np.stack([u,v,w],-1)[m]
    return tid,bc,zb
def normals(V,T):
    n=np.cross(V[T[:,1]]-V[T[:,0]],V[T[:,2]]-V[T[:,0]]);N=np.zeros_like(V)
    for k in range(3):np.add.at(N,T[:,k],n)
    return N/np.maximum(1e-12,np.linalg.norm(N,axis=1,keepdims=True))
