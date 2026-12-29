import re,json,struct,base64
from kafa import *
DD=D
A=1024;atlas=np.zeros((A,A,3),np.float32)
R=dict(ceket=(0,0,768,300),kol0=(768,0,128,300),kol1=(896,0,128,300),kafa=(0,300,512,512),bacak0=(512,300,192,400),bacak1=(704,300,192,400),kazak=(896,300,128,200),bogaz=(896,500,128,60),el=(896,560,128,140),kalca=(512,700,384,112),bot0=(0,812,256,130),bot1=(256,812,256,130),yaka=(512,812,384,84),siyah=(960,960,60,60))
V3=[];U3=[];N3=[];I3=[];W3=[];nv=0
# --- iskelet (askerinkiyle aynı) ---
g=open('/home/claude/test/asker.glb','rb').read();n=struct.unpack('<I',g[12:16])[0];J=json.loads(g[20:20+n])
def acc(i):
    a=J['accessors'][i];bv=J['bufferViews'][a['bufferView']];off=20+n+8+bv.get('byteOffset',0)+a.get('byteOffset',0);c={'SCALAR':1,'VEC2':2,'VEC3':3,'VEC4':4,'MAT4':16}[a['type']];t={5126:'<f4',5123:'<u2',5121:'u1',5125:'<u4'}[a['componentType']]
    return np.frombuffer(g,t,a['count']*c,off).reshape(-1,c)
sk=J['skins'][0];IB=acc(sk['inverseBindMatrices']).reshape(-1,4,4).transpose(0,2,1).astype(float)
jn=[J['nodes'][q]['name'].replace('mixamorig:','') for q in sk['joints']];Bd={k:np.linalg.inv(m) for k,m in zip(jn,IB)}
from scipy.spatial.transform import Rotation
nd=[n for n in J['nodes'] if n['name'].startswith('mixamorig')];names=[n['name'].replace('mixamorig:','') for n in nd];bi={k:i for i,k in enumerate(names)};par={}
for n_ in nd:
    for c in n_.get('children',[]):par[J['nodes'][c]['name'].replace('mixamorig:','')]=n_['name'].replace('mixamorig:','')
FK=.8;ANG=np.radians(90-11);local={}
for n_ in nd:
    k=n_['name'].replace('mixamorig:','')
    if k in Bd:local[k]=np.linalg.inv(Bd[par[k]])@Bd[k] if k in par else Bd[k]
    else:
        m=np.eye(4);m[:3,:3]=Rotation.from_quat(n_['rotation']).as_matrix();m[:3,3]=n_['translation'];local[k]=m;Bd[k]=Bd[par[k]]@m
    if re.search('Hand(Thumb|Index|Middle|Ring|Pinky)',k):local[k]=local[k].copy();local[k][:3,3]*=FK
W0={}
for k in names:
    W0[k]=W0[par[k]]@local[k] if k in par and par[k] in W0 else local[k]
    if k in('LeftArm','RightArm'):
        a=-ANG if k[0]=='L' else ANG;c,s=np.cos(a),np.sin(a);Q=np.array([[c,0,s],[0,1,0],[-s,0,c]]);W0[k]=W0[k].copy();W0[k][:3,:3]=Q@W0[k][:3,:3]
pos={k:W0[k][:3,3] for k in names}
for k in('LeftArm','LeftForeArm','LeftHand','LeftHandIndex1','LeftHandPinky1','LeftHandMiddle1','RightHand','RightArm','RightHandIndex1','RightHandPinky1'):print(k,np.round(pos[k],1))
def add(P,T,UV,Wt,region,N=None):
    """P yer, T üçgen (dışarı bakan), UV bölge içi 0..1"""
    global nv
    x,y,w,h=R[region];uv=np.stack([(x+1.5+UV[:,0]*(w-3))/A,(y+1.5+UV[:,1]*(h-3))/A],1)
    if N is None:
        k=np.unique(np.round(P,3),axis=0,return_inverse=True)[1].ravel();m=np.zeros((k.max()+1,3));nn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
        for j in range(3):np.add.at(m,k[T[:,j]],nn)
        N=m[k];N/=np.maximum(1e-9,np.linalg.norm(N,axis=1,keepdims=True))
    V3.append(P);U3.append(uv);N3.append(N);I3.append(T+nv);W3.append(Wt);nv+=len(P)
def grid(m,k,flip=False):
    i=np.arange(m-1)[:,None]*k+np.arange(k-1)[None];i=i.ravel();t=np.vstack([np.stack([i,i+1,i+k],1),np.stack([i+1,i+k+1,i+k],1)])
    return t[:,::-1] if flip else t
def outward(P,T,c):
    """üçgen yönünü merkez eğrisine göre dışarı çevirir"""
    nn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);d=(nn*(P[T].mean(1)-c[T].mean(1))).sum();return T if d>0 else T[:,::-1]
def paint(region,f):
    x,y,w,h=R[region];u,v=np.meshgrid((np.arange(w)-1)/(w-3),(np.arange(h)-1)/(h-3));u=np.clip(u,0,1);v=np.clip(v,0,1)
    atlas[y:y+h,x:x+w]=f(u.ravel(),v.ravel()).reshape(h,w,3)
def tab(*a):
    a=np.array(a,float);return lambda r:np.interp(r,a[:,0],a[:,1])
def blendw(z,cent):
    """sıralı kemikler arasında doğrusal ağırlık"""
    zs=np.array([c[1] for c in cent]);o=[{} for _ in z]
    for i,v in enumerate(z):
        j=np.searchsorted(zs,v)
        if j==0:o[i]={cent[0][0]:1.}
        elif j==len(zs):o[i]={cent[-1][0]:1.}
        else:
            t=(v-zs[j-1])/(zs[j]-zs[j-1]);t=t*t*(3-2*t);o[i]={cent[j-1][0]:1-t,cent[j][0]:t}
    return o
SP=[('Hips',104),('Spine',117),('Spine1',129),('Spine2',141)]
zr=lambda r:np.where(np.asarray(r)<=112,155.5+(112-np.asarray(r))*.306,np.interp(r,[112,125,140,300,315,345],[155.5,151.7,147.9,102.5,97.5,88]))
yr=tab((82,-5.9),(112,-5.9),(140,-5),(200,-3),(300,0),(345,.5))
Y=lambda Z,r:(Z-668)*.285+yr(r)
sg=lambda s,e:np.sign(s)*np.abs(s)**e
mirS=lambda Z:1827-Z # soldan görünüş
def mix(ws,cs,lim=150):
    ws=[w*np.clip((lim-c.min(1))/25,0,1)+1e-7*(c.min(1)<lim) for w,c in zip(ws,cs)];s=sum(ws)+1e-9;return (sum(w[:,None]*c for w,c in zip(ws,cs))+1e-9*np.array([30,27,25]))/s[:,None]
# --- ceket ---
seams=[104,118,135,150,172,194,214,236,256,277,293,303]
def puff(r):
    r=np.asarray(r,float);o=np.zeros_like(r)
    for a,b in zip(seams[:-1],seams[1:]):
        m=(r>=a)&(r<=b);o[m]=np.sqrt(np.maximum(0,np.sin(np.pi*(r[m]-a)/(b-a))))
    return o*2.6-1
ja=tab((97,30),(101,39),(104,46),(110,57),(118,66),(127,70),(140,69),(165,66),(215,65),(265,66),(290,67),(303,67))
jb=tab((97,640),(104,627),(115,620),(125,614),(140,610),(165,608),(300,608));jf=tab((97,684),(104,694),(115,703),(125,708),(140,712),(165,717),(190,722),(215,725),(240,728),(265,729),(303,729))
eL=tab((97,112),(104,103),(118,106),(140,110),(165,110),(190,107),(215,104),(240,101),(265,97),(290,93),(303,90));eR=tab((97,166),(104,176),(118,170),(140,161),(165,162),(190,165),(215,168),(240,171),(265,173),(290,175),(303,177))
E1=.72
def jac(r,q):
    """q 0..1: sol açıklık kenarından (resimde sol) arkadan dolanıp sağ kenara"""
    a=ja(r);tl=-np.arcsin(np.clip((138-eL(r))/a,0,1)**(1/E1));tr=np.arcsin(np.clip((eR(r)-138)/a,0,1)**(1/E1))
    return tl+(q)*(-2*np.pi+tr-tl)
def jpos(r,q,off=0):
    th=jac(r,q);a=ja(r)+puff(r)+off;c=(jb(r)+jf(r))/2;d=(jf(r)-jb(r))/2+puff(r)+off
    X=a*sg(np.sin(th),E1);Z=c+d*sg(np.cos(th),E1);return X,Z,th
rows=[97,100.5,104]
for a,b in zip(seams[:-1],seams[1:]):rows+=list(a+(b-a)*np.array([.12,.35,.65,.9,1]))
rows=np.array(rows);nq=49;q=np.linspace(0,1,nq);q=(q+.06*np.sin(4*np.pi*q)/(4*np.pi)*0)
r2,q2=np.meshgrid(rows,q,indexing='ij');X,Z,_=jpos(r2.ravel(),q2.ravel())
P=np.stack([-X*.31,Y(Z,r2.ravel()),zr(r2.ravel())],1)
c0=np.stack([0*X,Y((jb(r2.ravel())+jf(r2.ravel()))/2,r2.ravel()),P[:,2]],1)
def torsow(P):
    w=blendw(P[:,2],SP)
    for i,p in enumerate(P):
        k=np.clip((abs(p[0])-13)/8,0,1)*np.clip((p[2]-136)/8,0,1)*.55
        if k>0:
            w[i]={b:v*(1-k) for b,v in w[i].items()};w[i]['LeftShoulder' if p[0]<0 else 'RightShoulder']=k
    return w
T=outward(P,grid(len(rows),nq),c0);uv=np.stack([q2.ravel(),(r2.ravel()-97)/206],1);add(P,T,uv,torsow(P),'ceket')
JP=P.reshape(len(rows),nq,3)
def jt(u,v):
    r=97+v*206;X,Z,th=jpos(r,u);c=np.cos(th);ed=np.interp(r,[104,115,128,145,165,303],[40,50,60,62,59,61]);X=X*.955;Xa=np.abs(X);Xf=np.sign(X)*np.where(Xa>45,45+(Xa-45)*np.clip((ed-45)/22,.05,1),Xa);Xf=np.sign(X)*np.minimum(np.abs(Xf),ed);f=samp(138+Xf,np.maximum(r,108));b=samp(905.5-Xf*.98,np.maximum(r,106))
    wf=np.clip(c+.12,0,1)**1.5;wb=np.clip(-c+.12,0,1)**1.5;return mix([wf,wb],[f,b])
paint('ceket',jt)
# kenar kalınlığı: ön kenarlar ve etek içe kıvrılır
def lip(S,D,region='siyah',flip=None,cen=None):
    m=len(S);P=np.vstack([S,(S+D*.35)+0,S+D]);T=grid(3,m);UV=np.tile([[.5,.5]],(len(P),1));return P,T,UV
for col,s in((0,1),(-1,-1)):
    S=JP[:,col];D=np.tile([[s*1.0,-3.2,0]],(len(S),1));P=np.vstack([S,S+D]);T=grid(2,len(S));nn=np.cross(P[T[0,1]]-P[T[0,0]],P[T[0,2]]-P[T[0,0]])
    if nn[0]*s*-1<0:T=T[:,::-1]
    add(P,T,np.tile([[.5,.5]],(len(P),1)),torsow(P),'siyah')
S=JP[-1];C=np.array([0,-1,0]);D=(C-S)*[1,1,0];D=D/np.linalg.norm(D,axis=1,keepdims=True)*3.5+[0,0,1.5];P=np.vstack([S,S+D]);T=grid(2,nq);nn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]])
add(P,T if nn[:,2].sum()<0 else T[:,::-1],np.tile([[.5,.5]],(len(P),1)),torsow(P),'siyah')
# --- kazak (açıklıkta görünür) ---
rr=np.linspace(108,304,14);qq=np.linspace(-1,1,13);r2,q2=[a.ravel() for a in np.meshgrid(rr,qq,indexing='ij')]
hw=48+0*r2;Xk=q2*hw;Zk=jf(r2)-9-13*np.abs(q2)**2.2+3*np.sin((r2-108)/196*np.pi)
P=np.stack([-Xk*.31,Y(Zk,r2),zr(r2)-np.where(r2>300,0,0)],1);T=outward(P,grid(14,13),P-[0,5,0]);add(P,T,np.stack([(q2+1)/2,(r2-108)/196],1),torsow(P),'kazak')
def kt(u,v):
    r=108+v*196;x=138+(u*2-1)*48;l=eL(r)+6;h=eR(r)-7;x=np.clip(x,l,h);r=np.clip(r,122,289);return samp(x,r)*.8+1
paint('kazak',kt)
# --- boğaz (balıkçı yaka) ---
ph=np.linspace(-np.pi,np.pi,29);top=lambda p:zr(96+12*np.cos(p)-2*np.cos(2*p));L=np.array([0,.12,.5,1])
P=[];uv=[]
for k,l in enumerate(L):
    a=25.5+[-1,1,1.2,4][k];d=25+[-1,1,1.5,5][k];x=a*np.sin(ph);z0=672+d*np.cos(ph)*np.where(np.cos(ph)>0,1.0,1.05);z=top(ph)*(1-l)+zr(128-14*(np.cos(ph)<0)*np.abs(np.cos(ph)))*l+(0.0 if k else -.3)
    P.append(np.stack([-x*.31,(z0-676)*.306-3.5,z],1));uv.append(np.stack([(ph+np.pi)/2/np.pi,l+0*ph],1))
P=np.vstack(P);T=outward(P,grid(4,29),P*[0,0,1]+[0,-4,0]);add(P,T,np.vstack(uv),[{'Neck':.7,'Spine2':.3} if z>154 else {'Neck':.25,'Spine2':.75} for z in P[:,2]],'bogaz')
paint('bogaz',lambda u,v:samp(138+20*np.sin((u*2-1)*np.pi),114+v*7)*.9+1)
# --- dik yaka ---
kp=np.array([[-46,106,704],[-49,101,690],[-46,95,672],[-37,87,652],[-20,83,640],[0,82,637]],float);kb=np.array([[-31,125,709],[-43,117,697],[-48,110,676],[-41,106,651],[-23,104,634],[0,103,629]],float)
def ring(k):
    f=np.vstack([k,(k*[-1,1,1])[-2::-1]]);t=np.linspace(0,1,len(f));u=np.linspace(0,1,33);return RBFInterpolator(t[:,None],f,kernel='cubic')(u[:,None])
def cyk(a,off):
    c=np.array([0,0,672.]);X=a[:,0].copy();Z=a[:,2].copy();d=np.hypot(X,Z-672);X+=X/d*off;Z=Z+(Z-672)/d*off;return np.stack([-X*.31,(Z-676)*.306-3.5,zr(a[:,1])],1)
kt_,kb_=ring(kp),ring(kb)
prof=[(1,2.5),(.62,4),(.25,3),(0,1),(-.06,-1.5),(.1,-4),(1,-5)] # l:0 üst, 1 alt
P=np.vstack([cyk(kt_*(1-l)+kb_*l,o) for l,o in prof]);uv=np.vstack([np.stack([np.linspace(0,1,33),np.full(33,k/6)],1) for k in range(7)])
c=np.vstack([cyk(kt_*(1-l)+kb_*l,-1.4) for l,o in prof]);T=grid(7,33);T0=outward(P,T[np.isin(T//33,[0,1]).any(1)],c);same=np.array_equal(T0[0],T[np.isin(T//33,[0,1]).any(1)][0]);T=T if same else T[:,::-1]
add(P,T,uv,[{'Spine2':1.} for _ in P],'yaka')
def yt(u,v):
    k=v*6;l=np.interp(k,[0,1,2,3,4,6],[.96,.62,.25,.08,.08,.5]);u=np.clip(u,.02,.98);a=RBFInterpolator(np.linspace(0,1,11)[:,None],np.vstack([kp,(kp*[-1,1,1])[-2::-1]]),kernel='cubic')(u[:,None]);b=RBFInterpolator(np.linspace(0,1,11)[:,None],np.vstack([kb,(kb*[-1,1,1])[-2::-1]]),kernel='cubic')(u[:,None])
    p=a*(1-l[:,None])+b*l[:,None];X,r,Z=p.T;wb=np.clip((668-Z)/14,0,1);s=np.where(X<0,1,0);S1=samp(Z,r+1);S2=samp(mirS(Z),r+2);Bk=samp(905.5-X*.93,r+2)
    dol=samp(885+42*np.abs(((u*3)%2)-1),86+14*l);o=mix([wb,(1-wb)*s,(1-wb)*(1-s),.02+0*s],[Bk,S1,S2,dol],110);return np.where((k>3.5)[:,None],np.minimum(o*.6,40)+6,np.minimum(o,150))
paint('yaka',yt)
# --- kollar ---
kout=tab((118,72),(125,64),(140,57),(165,49),(190,45),(215,40),(240,36),(265,34),(290,32),(300,33),(308,37));kin=tab((118,92),(140,88),(165,80),(190,72),(215,70),(240,70),(265,68),(290,64),(300,62),(308,61))
bout=tab((118,846),(135,829),(150,819),(175,815.7),(200,811),(225,807.5),(250,807),(275,807.5),(300,810),(308,813));bin_=tab((118,866),(150,850),(175,845),(225,844),(250,843),(275,841),(300,838),(308,833))
sb=tab((118,640),(140,630),(165,628),(190,630),(215,632),(240,638),(265,648),(290,663),(300,671),(308,676));sf=tab((118,668),(140,678),(165,678),(190,680),(215,677),(240,683),(265,688),(290,697),(308,697))
rowt=tab((-7,120),(0,138),(23.16,222),(47.2,300),(49.5,308))
ks=np.concatenate([[-7.2,-6.6,-5,-2.6]]+[np.array([a+.4,a+1.6,a+3.4,a+4.5]) for a in np.arange(0,44,4.75)]+[[47.3,47.6,49.2,49.6]])
def rad(t):
    rx=np.interp(t,[0,8,16,23,31,39,46],[5.9,5.9,5.7,5.5,5.2,5.0,4.7]);ry=np.interp(t,[0,8,16,23,31,39,46],[7.1,7.3,7.1,6.6,6.0,5.6,5.1]);p=np.abs(np.sin(np.pi*((t)%4.75)/4.75))**.5*.55-.2
    cap=np.sqrt(np.clip(1-((np.minimum(t,0))/7.3)**2,0,1));o=(t<47.2);rx=np.where(o,rx+p,3.9);ry=np.where(o,ry+p,4.2);return rx*cap,ry*cap
M=21;ph=np.linspace(0,2*np.pi,M)
for side,sn in((0,1),(1,-1)): # 0: resimde sol = kişinin sağı (x>0)
    nm='Right' if sn>0 else 'Left';S=pos[nm+'Arm'];d=pos[nm+'ForeArm']-S;d/=np.linalg.norm(d);e2=np.array([0,1.,0]);e1=np.cross(e2,d);e1*=np.sign(e1[0]*sn)
    t2,p2=[a.ravel() for a in np.meshgrid(ks,ph,indexing='ij')];rx,ry=rad(t2);rx=np.where(t2>49.5,rx*.72,rx);ry=np.where(t2>49.5,ry*.72,ry);C=S+t2[:,None]*d;P=C+(rx*np.sin(p2))[:,None]*e1+(ry*np.cos(p2))[:,None]*e2
    T=outward(P,grid(len(ks),M),C);w=[]
    for t in t2:
        if t<5:k=np.clip((5-t)/12,0,1)*.6;w.append({nm+'Shoulder':k,nm+'Arm':1-k})
        else:k=np.clip((t-23.16)/9+.5,0,1);k=k*k*(3-2*k);h=np.clip((t-46)/6,0,1)*.6;w.append({nm+'Arm':1-k,nm+'ForeArm':k*(1-h),nm+'Hand':k*h})
    v=(t2+7.2)/56.8;add(P,T,np.stack([p2/2/np.pi,v],1),w,'kol%d'%side)
    def st(u,v,side=side):
        t=v*56.8-7.2;r=rowt(t);p=u*2*np.pi;o=np.sin(p);f=np.cos(p) # o: dışa, f: öne
        m=lambda a,b,s:(a+b)/2+(b-a)/2*s*.86
        F=samp(m(kin(r),kout(r),o) if side==0 else 279.5-m(kin(r),kout(r),o),r);K=samp(m(bin_(r),bout(r),o) if side==1 else 1811-m(bin_(r),bout(r),o),r+1);Q=samp(m(sb(r),sf(r),f) if side==0 else mirS(m(sb(r),sf(r),f)),r+(0 if side==0 else 1))
        return mix([np.clip(f,0,1)**2+.004,np.clip(-f,0,1)**2+.004,np.clip(o,0,1)**2+.25*np.clip(-o,0,1)**2],[F,K,Q])
    paint('kol%d'%side,st)
# --- kalça ---
pa=tab((285,58),(300,62),(315,64),(335,65),(343,64));pbk=tab((285,618),(300,622),(315,627),(340,638),(345,640));pfr=tab((285,712),(300,713),(315,713),(340,707),(345,705))
rk=np.array([286,298,308,318,328,336,342,346,349.]);sc=np.array([1,1,1,1,1,1,.985,.86,.45]);E2=.68;M=33;ph=np.linspace(-np.pi,np.pi,M)
r2,p2=[a.ravel() for a in np.meshgrid(rk,ph,indexing='ij')];s2=np.repeat(sc,M);X=pa(r2)*sg(np.sin(p2),E2)*s2;Zc=(pbk(r2)+pfr(r2))/2;Zz=Zc+(pfr(r2)-pbk(r2))/2*sg(np.cos(p2),E2)*np.where(s2<.9,s2,1)
P=np.stack([-X*.30,Y(Zz,r2),zr(np.minimum(r2,345))-np.maximum(0,r2-345)*.5],1);C=np.stack([0*X,Y(Zc,r2),P[:,2]*0+97],1)
w=[]
for x,y_,z in P:
    k=np.clip((99-z)/12,0,1)*.6;l=np.clip(.5-x/8,0,1);w.append({'Hips':1-k,'LeftUpLeg':k*l,'RightUpLeg':k*(1-l)})
add(P,outward(P,grid(len(rk),M),C),np.stack([(p2+np.pi)/2/np.pi,(np.minimum(r2,346)-286)/60],1),w,'kalca')
def pt(u,v):
    r=286+v*60;p=(u*2-1)*np.pi;X=pa(r)*sg(np.sin(p),E2)*.95;rf=np.maximum(r,308);rf=np.where(np.abs(X)<38,np.maximum(rf,300),rf);c=np.cos(p);return mix([np.clip(c+.15,0,1)**1.5,np.clip(-c+.15,0,1)**1.5],[samp(138+X,np.minimum(rf,341)),samp(905.5-X*.97,np.minimum(np.maximum(r,306),341))])*1.0
paint('kalca',pt)
# --- bacaklar ---
rl=np.array([322,332,345,358,372,387,402,415,425,433,441,450,462,475,488,500,508,515,522,529,536,543,550,555,558,559])
fo=tab((322,72),(345,72),(365,72),(390,75),(415,77),(440,73),(465,72),(490,70),(515,69),(530,69),(550,71),(559,72));fi=tab((322,137),(345,136.5),(365,130),(390,124),(415,120),(440,113),(465,115),(490,113),(515,107),(530,109),(550,103),(559,102))
bo=tab((322,843),(345,843),(400,844),(425,842),(450,839),(475,836),(500,835),(525,833),(550,837),(559,838));bi_=tab((322,905),(345,905),(375,897),(400,890),(425,886),(450,881),(475,879),(500,876),(525,876),(550,871),(559,870))
lb=tab((322,632),(345,638),(365,639),(390,638),(415,636),(440,631),(465,629),(490,628),(515,630),(540,632),(559,633));lf=tab((322,710),(345,706),(365,701),(390,695),(415,686),(440,681),(465,673),(490,672),(515,674),(540,673),(559,672))
zl=lambda r:np.interp(r,[322,345,432,553,560],[95.5,88,57.5,12.5,10])
M=21;ph=np.linspace(0,2*np.pi,M)
for side,sn in((0,1),(1,-1)):
    nm='Right' if sn>0 else 'Left';r2,p2=[a.ravel() for a in np.meshgrid(rl,ph,indexing='ij')];z=zl(r2);H,K,F_=[pos[nm+k] for k in('UpLeg','Leg','Foot')]
    cx=np.interp(z,[F_[2],K[2],H[2]],[F_[0],K[0],H[0]]);cy=np.interp(z,[F_[2],K[2],H[2]],[F_[1]+.6,K[1],H[1]+.6]);a=(fi(r2)-fo(r2))/2*.30;b=(lf(r2)-lb(r2))/2*.29;end=np.where(r2>558.5,.8,1);a=a*end;b=b*end
    a=np.where(r2<346,np.minimum(a,8.9),a);cx=cx-sn*np.where(r2<346,.0,0)
    P=np.stack([cx+sn*a*sg(np.sin(p2),.9),cy+b*sg(np.cos(p2),.9),z],1);C=np.stack([cx,cy,z],1);w=[]
    for q_ in z:
        h=np.clip((q_-88)/9,0,1)*.45;k=np.clip((K[2]-q_)/11+.5,0,1);k=k*k*(3-2*k);f=np.clip((17-q_)/9,0,1)*.45;w.append({'Hips':h,nm+'UpLeg':(1-k)*(1-h),nm+'Leg':k*(1-f),nm+'Foot':k*f})
    add(P,outward(P,grid(len(rl),M),C),np.stack([p2/2/np.pi,(r2-322)/237],1),w,'bacak%d'%side)
    def lt(u,v,side=side):
        r=322+v*237;p=u*2*np.pi;o=np.sin(p);f=np.cos(p);m=lambda a,b,s:(a+b)/2+(b-a)/2*s*.86
        x=m(fi(r),fo(r),o);y=m(bi_(r),bo(r),o);zz=m(lb(r),lf(r),f);rs=np.maximum(r,357);sx=m(lb(rs),lf(rs),f)
        F=samp(x if side==0 else 280-x,np.minimum(r,543));K_=samp(y if side==1 else 1811-y,r);Q=samp(sx if side==0 else mirS(sx),rs)
        return mix([np.clip(f,0,1)**2+.004,np.clip(-f,0,1)**2+.004,np.clip(np.abs(o),0,1)**2*np.where(o>0,1,.7)],[F,K_,Q])
    paint('bacak%d'%side,lt)
# --- botlar ---
bt=tab((630,561),(640,552),(655,550),(672,556),(682,562),(690,567),(700,572),(708,575),(714,580),(718,586));bs=tab((630,588),(655,590),(690,594),(718,593));bw=tab((630,9),(634,12.5),(645,13.5),(660,13.5),(675,15),(690,16.5),(702,16),(710,13.5),(715,9),(718,4))
Zb=np.array([629.5,630,631.5,635,642,650,660,670,678,686,694,702,708,712,715,717.3,718]);M=17;al=np.linspace(0,1,M) # dış tabandan üstten iç tabana
for side,sn in((0,1),(1,-1)):
    nm='Right' if sn>0 else 'Left';F_=pos[nm+'Foot'];P=[];uv=[]
    for i,z in enumerate(Zb):
        h=(590-bt(z))*.31;wd=bw(z)*.31
        if i in(0,len(Zb)-1):wd*=.2;h*=.55
        # taban dik, üst yuvarlak
        an=np.interp(al,[0,.1,.2,.8,.9,1],[0,0,0,1,1,1])*np.pi;x=np.cos(an)*wd;zz=np.sin(an)**.8*(h-3)+3;zz=np.interp(al,[0,.1],[0,3])*(al<=.1)+np.interp(al,[.9,1],[3,0])*(al>=.9)+zz*((al>.1)&(al<.9));x=x*np.where((al<.12)|(al>.88),1.05,1)
        if i in(0,len(Zb)-1):zz=np.clip(zz,.8,None)
        P.append(np.stack([F_[0]+sn*x+sn*np.interp(z,[640,718],[0,1.6]),np.full(M,(z-630)*.318-9.8),zz],1));uv.append(np.stack([np.full(M,(z-629.5)/88.5),al],1))
    P=np.vstack(P);C=np.stack([np.full(len(P),F_[0]),P[:,1],np.full(len(P),4.)],1);T=outward(P,grid(len(Zb),M),C);w=[]
    for y in P[:,1]:k=np.clip((y-9.5)/6,0,1);w.append({nm+'Foot':1-k,nm+'ToeBase':k})
    add(P,T,np.vstack(uv),w,'bot%d'%side)
    # topuk ve burun kapağı
    for i_ in(0,len(Zb)-1):
        cc=P[i_*M:(i_+1)*M];S=np.vstack([cc,cc.mean(0)[None]]);T=np.array([[a_,a_+1,M] for a_ in range(M-1)]+[[M-1,0,M]]);nn=np.cross(S[T[:,1]]-S[T[:,0]],S[T[:,2]]-S[T[:,0]])[:,1].sum();T=T if (nn<0)==(i_==0) else T[:,::-1]
        add(S,T,np.tile([[.03 if i_==0 else .97,.12]],(M+1,1)),[w[i_*M]]*(M+1),'bot%d'%side)
    # taban altı
    E=P.reshape(len(Zb),M,3);S=np.vstack([E[:,0],E[:,-1]]);T=grid(2,len(Zb));nn=np.cross(S[T[:,1]]-S[T[:,0]],S[T[:,2]]-S[T[:,0]]);add(S,T if nn[:,2].sum()<0 else T[:,::-1],np.tile([[.5,.5]],(len(S),1)),w[::M]*2,'siyah')
    def ft(u,v,side=side):
        z=np.clip(629.5+u*88.5,632.5,715);k=1-np.abs(v*2-1);t=bt(z)+3.5;s=bs(z)-1.5;r=np.interp(k,[0,.2,1],[0,.3,1]);r=s+(t-s)*np.where(k<.2,k/.2*.28,.28+.72*np.sin(np.clip(k-.2,0,1)/.8*np.pi/2)**.8)
        return np.minimum(samp(z,r),np.array([[88,96,104]]))*np.array([[.7,.66,.63]])
    paint('bot%d'%side,ft)
paint('siyah',lambda u,v:np.tile([[16,14,13]],(len(u),1)))
# --- kafa ---
Ph,Nh,Th,O,Ms,UVh=head();lo,hi=UVh.min(0),UVh.max(0);x,y,wx,hy=R['kafa'];uv=(UVh-lo)/(hi-lo);uv[:,1]=1-uv[:,1]
from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
nc,lb_=connected_components(coo_matrix((np.ones(len(Th)*2),(np.r_[Th[:,0],Th[:,1]],np.r_[Th[:,1],Th[:,2]])),(len(uv),len(uv))),False);sz=np.bincount(lb_);od=np.argsort(-sz);print('ada',sz[od][:12]);slot=[(0,0,.66,1)]+[(.67,.0+.125*k_,.33,.12) for k_ in range(8)];nu=uv*0
for k_,l_ in enumerate(od):
    m_=lb_==l_;a_,b_=uv[m_].min(0),uv[m_].max(0);q_=slot[min(k_,8)];nu[m_]=np.array(q_[:2])+(uv[m_]-a_)/np.maximum(b_-a_,1e-6)*np.array(q_[2:])*.985
uv=nu
P=np.stack([-Ph[:,0]*.2375,(Ph[:,2]-675)*.2375-3.5,155.5+(749-Ph[:,1])*.2375],1);N=np.stack([-Nh[:,0],Nh[:,2],-Nh[:,1]],1)
w=[]
for p,o in zip(P,O):
    k=np.clip((7.25-o[1])/.35,0,1)*np.clip((.95-o[2])/.3,0,1);w.append({'Head':1-k,'Neck':k})
# boyun, balıkçı yakanın içinde kalsın
nk=np.array([a['Neck'] for a in w]);P[:,0]*=1-.12*nk;P[:,1]=P[:,1]*(1-.1*nk)-.35*nk
add(P,outward(P,Th,P*0+[0,-1,167]),uv,w,'kafa',N)
S=2;q=np.stack([1.5+uv[:,0]*(wx-3),1.5+uv[:,1]*(hy-3),0*uv[:,0]],1)*S;i,b,_=raster(q,Th,wx*S,hy*S);m=i>=0;p=(Ph[Th[i]]*b[...,None]).sum(2)[m];nn=(Ms[Th[i]]*b[...,None]).sum(2)[m];nn/=np.linalg.norm(nn,axis=1,keepdims=True)
c,_=headcolor(p,nn);t=np.zeros((hy*S,wx*S,3),np.float32);t[m]=np.clip(c,0,255)
def fill(t,m,it):
    m=m.astype(np.float32)
    for _ in range(it):
        k=cv2.blur(m,(3,3));a=cv2.blur(t*m[...,None],(3,3));n=(m==0)&(k>0);t[n]=a[n]/k[n][:,None];m[n]=1
    return t
atlas[y:y+hy,x:x+wx]=cv2.resize(fill(t,m,14),(wx,hy),interpolation=cv2.INTER_AREA)
# --- eller ---
RJ=json.load(open(DD+'rigs/default.mhskel'));WJ=json.load(open(DD+'rigs/default_weights.mhw'))['weights']
jo=lambda k:V[RJ['joints'][k]].mean(0);ax=lambda p:np.stack([-p[...,0],p[...,2],p[...,1]],-1)
fn={'1':'Thumb','2':'Index','3':'Middle','4':'Ring','5':'Pinky'};first=True
for s,nm in(('L','Left'),('R','Right')):
    BW={}
    for b,l in WJ.items():
        if b.endswith('.'+s) and re.match('wrist|metacarpal|finger|lowerarm02',b):
            for v,wt in l:BW.setdefault(v,{})[b]=wt
    keep=np.zeros(len(V),bool)
    for v,d in BW.items():
        if sum(x for b,x in d.items() if 'lowerarm' not in b)>.25:keep[v]=True
    f=(G=='body')&keep[F].all(1);f4,t4=F[f],FT[f];T=np.vstack([f4[:,[0,1,2]],f4[:,[0,2,3]]]);Tt=np.vstack([t4[:,[0,1,2]],t4[:,[0,2,3]]])
    h=lambda b:ax(jo(RJ['bones'][b]['head']));e=lambda b:ax(jo(RJ['bones'][b]['tail']))
    def frame(a,l):a=a/np.linalg.norm(a);l=l-a*(l@a);l/=np.linalg.norm(l);return np.stack([a,l,np.cross(a,l)],1)
    hw_=h('wrist.'+s);A0=frame(h('finger3-1.'+s)-hw_,h('finger2-1.'+s)-h('finger5-1.'+s));A1=frame(pos[nm+'HandMiddle1']-pos[nm+'Hand'],pos[nm+'HandIndex1']-pos[nm+'HandPinky1'])
    K=np.linalg.norm(pos[nm+'HandMiddle1']-pos[nm+'Hand'])/np.linalg.norm(h('finger3-1.'+s)-hw_)*1.0;Rh=A1@A0.T;X={}
    if first:print('el ölçeği',K)
    for i in fn:
        for j in'123':
            b=f'finger{i}-{j}.{s}';B0=nm+'Hand'+fn[i]+j;B1=nm+'Hand'+fn[i]+str(int(j)+1);a=Rh@(e(b)-h(b));a/=np.linalg.norm(a);c=pos[B1]-pos[B0] if B1 in pos else pos[B0]-pos[nm+'Hand'+fn[i]+'2'];c=c/np.linalg.norm(c)
            vx=np.cross(a,c);cs=a@c;sk_=np.array([[0,-vx[2],vx[1]],[vx[2],0,-vx[0]],[-vx[1],vx[0],0]]);X[b]=((np.eye(3)+sk_+sk_@sk_/(1+cs))@Rh,h(b),pos[B0],B0)
    key={};O_=[];Uh=[];TT=np.zeros_like(T)
    for i in range(len(T)):
        for j in range(3):
            q_=(T[i,j],Tt[i,j])
            if q_ not in key:key[q_]=len(O_);O_.append(T[i,j]);Uh.append(VT[Tt[i,j]])
            TT[i,j]=key[q_]
    P=[];w=[]
    for v in O_:
        p=ax(V[v]);ac=np.zeros(3);tw=0;o={}
        for b,x_ in BW[v].items():
            if b in X:Rr,h0,h1,B0=X[b];t_=h1+Rr@(p-h0)*K
            else:t_=pos[nm+'Hand']+Rh@(p-hw_)*K;B0=nm+'Hand'
            ac+=x_*t_;tw+=x_;o[B0]=o.get(B0,0)+x_
        P.append(ac/tw);w.append({k:x_/tw for k,x_ in o.items()})
    P=np.array(P);c=P.mean(0);d=pos[nm+'Hand']-pos[nm+'ForeArm'];d/=np.linalg.norm(d);C=pos[nm+'Hand']+((P-pos[nm+'Hand'])@d)[:,None]*d
    Uh=np.array(Uh);lo,hi=Uh.min(0),Uh.max(0);uv=(Uh-lo)/(hi-lo);uv[:,1]=1-uv[:,1];uv[:,1]=np.where(uv[:,1]<.3,uv[:,1]*.4,.15+(uv[:,1]-uv[uv[:,1]>=.3,1].min())/(1-uv[uv[:,1]>=.3,1].min())*.85);uv[:,1]=uv[:,1]*.48+(0 if s=='L' else .52);add(P,outward(P,TT,C),uv,w,'el')
    if 1:
        first=False;x,y,wx,hy=R['el'];S=2;q=np.stack([1.5+uv[:,0]*(wx-3),1.5+uv[:,1]*(hy-3),0*uv[:,0]],1)*S;i,b,_=raster(q,TT,wx*S,hy*S);m=i>=0
        NN=N3[-1];cu=np.zeros(len(P));cn=np.zeros(len(P))
        for a in range(3):
            for b_ in range(3):
                if a!=b_:np.add.at(cu,TT[:,a],((P[TT[:,b_]]-P[TT[:,a]])*NN[TT[:,a]]).sum(1));np.add.at(cn,TT[:,a],1)
        cu=np.clip(1-cu/np.maximum(cn,1)*2.2,.6,1.12);sh=(cu[TT[i]]*b).sum(2);rg=np.random.default_rng(3).normal(0,1,(hy*S,wx*S)).astype(np.float32);rg=cv2.GaussianBlur(rg,(0,0),3)*3
        sk1=np.median(IMG[312:330,42:58].reshape(-1,3),0);print('ten',sk1);t=np.zeros((hy*S,wx*S,3),np.float32);t[m]=(sk1*(sh+.03*rg)[...,None])[m];hf=slice(0,hy//2) if s=='L' else slice(hy//2,hy);atlas[y:y+hy,x:x+wx][hf]=cv2.resize(fill(t,m,8),(wx,hy),interpolation=cv2.INTER_AREA)[hf]
# --- birleştir ---
V3=np.vstack(V3);U3=np.vstack(U3);N3=np.vstack(N3);I3=np.vstack(I3);W3=sum(W3,[])
a=V3[I3];ar=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1);I3=I3[ar>1e-4]
si=np.zeros((nv,4),np.uint8);sw=np.zeros((nv,4))
for i,w in enumerate(W3):
    l=sorted(((x,k) for k,x in w.items() if x>.004),reverse=True)[:4];s=sum(x for x,_ in l)
    for j,(x,k) in enumerate(l):si[i,j]=bi[k];sw[i,j]=x/s
print('köşe',nv,'üçgen',len(I3),V3.min(0),V3.max(0))
# koyu kumaş oyunda okunabilsin diye hafif açılır
im=np.clip(atlas,0,255)/255;im=im**.86;im[300:812,:512]=(np.clip(atlas[300:812,:512],0,255)/255)**.95;im=np.clip(im*255,0,255).astype(np.uint8);cv2.imwrite('atlas.png',im);cv2.imwrite('atlas.webp',im,[cv2.IMWRITE_WEBP_QUALITY,88])
sw8=np.round(sw*255).astype(int);sw8[:,0]+=255-sw8.sum(1);lo=V3.min(0);sc=(V3.max(0)-lo).max()/65535
inv=[np.linalg.inv(W0[k]).T.ravel().round(6).tolist() for k in names]
hd=json.dumps({'v':nv,'i':int(I3.size),'lo':lo.round(5).tolist(),'s':sc,'fk':FK,'bones':names,'inv':inv},separators=(',',':')).encode();hd+=b' '*(-(len(hd)+4)%4)
bo_=struct.pack('<I',len(hd))+hd+np.round((V3-lo)/sc).astype('<u2').tobytes()+b'\0'*((-6*nv)%4)+np.round(np.clip(U3,0,1)*65535).astype('<u2').tobytes()+np.round(np.hstack([N3,np.zeros((nv,1))])*127).astype('i1').tobytes()+si.tobytes()+sw8.astype('u1').tobytes()+I3.astype('<u2').tobytes()
open('kisi.bin','wb').write(bo_);print(len(bo_));np.savez('kisi.npz',P=V3,U=U3,N=N3,T=I3)
