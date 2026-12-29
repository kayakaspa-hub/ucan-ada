import numpy as np,ctypes,heapq,json,cv2
from scipy.ndimage import gaussian_filter,gaussian_filter1d,distance_transform_edt,map_coordinates
rng=np.random.default_rng(11);GS=3.;NX,NZ=385,625;X0,Z0=-576.,-936.
xs=X0+GS*np.arange(NX);zs=Z0+GS*np.arange(NZ);X,Z=np.meshgrid(xs,zs)
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1));lerp=lambda a,b,t:a+(b-a)*t
def perlin(x,z,seed):
    r=np.random.default_rng(seed);p=r.permutation(256);p=np.r_[p,p];a=r.uniform(0,2*np.pi,256);xi=np.floor(x).astype(int);zi=np.floor(z).astype(int);xf=x-xi;zf=z-zi;f=lambda t:t*t*t*(t*(t*6-15)+10)
    def g(i,j):h=a[p[(p[(xi+i)&255]+zi+j)&255]];return np.cos(h)*(xf-i)+np.sin(h)*(zf-j)
    U,V=f(xf),f(zf);return 1.5*lerp(lerp(g(0,0),g(1,0),U),lerp(g(0,1),g(1,1),U),V)
def fbm(x,z,s,seed,o=5,ridge=False):
    t=0;A=1;n=0
    for k in range(o):
        v=perlin(x/s*2**k+k*17.3,z/s*2**k-k*9.1,seed+k);v=(1-np.abs(v)*2.0) if ridge else v;t=t+A*v;n+=A;A*=.5
    return t/n
axis=lambda z:220*np.sin(np.pi*z/800)*sm(0,1,np.clip((800-np.abs(z))/150,0,1)) if 0 else 220*np.sin(np.pi*np.clip(z,-800,800)/800)
def halfw(z):
    w=262+105*np.exp(-(z/230)**2);e=np.clip((np.abs(z)-740)/180,0,1);return w*np.sqrt(np.maximum(0,1-e*e))
U=X-axis(Z)
wx=X+fbm(X,Z,130,3)*46;wz=Z+fbm(X,Z,130,9)*46;Uw=wx-axis(np.clip(wz,-930,930))
# kıyı uzaklığı: maskeden gerçek mesafe
land=np.abs(Uw)<halfw(wz)*1.0;inl=(distance_transform_edt(land)-distance_transform_edt(~land))*GS
sib=sm(350,-350,Z) if 0 else 1-sm(-350,350,Z)
base=np.where(Z>0,lerp(15,5,sm(330,640,Z)),lerp(15,46,sm(0,1,np.clip((350-Z)/700,0,1))));base=lerp(lerp(15,5,sm(330,640,Z)),lerp(44,62,sm(330,640,-Z)),sib)
town=np.maximum(np.exp(-(np.hypot(X-axis(750.),(Z-750)*1.05)/172)**7),np.exp(-(np.hypot(X-axis(-750.),(Z+750)*1.05)/172)**7))
h=base+(fbm(X,Z,170,21)*17+fbm(X,Z,60,31)*5)*(1-town)
# merkezî dağ: adanın eğimine paralel uzanan büyük kütle
ct,st=np.cos(np.radians(40.7)),np.sin(np.radians(40.7));AL=X*st+Z*ct;AC=X*ct-Z*st
q=fbm(X,Z,190,41,4);AC2=AC+fbm(X,Z,95,51,4)*40;AL2=AL+q*60;d=np.sqrt((AC2/238)**2+(AL2/350)**2)
t=np.clip(1-d,0,1);prof=205*(.62*t**1.55+.38*t**.95)
def tepe(x,z,r,H):return H*np.clip(1-np.hypot(X-x+q*30,Z-z)/r,0,1)**1.3
prof=np.maximum(prof,0)+tepe(118,-122,105,38)+tepe(-95,150,110,34)+tepe(-150,-60,90,26)+tepe(135,75,95,22)
rid=fbm(X+q*40,Z,120,61,5,True);prof=prof+(rid-.35)*46*sm(.02,.35,t)*(1-sm(.9,1,t)*.7)
h=h+prof
# dağ eteğinden kıyıya yumuşak iniş; Siberia'da yüksek falez, Alderon'da kumsal
w=lerp(62,24,sib);k=sm(0,1,np.clip((inl+6)/w,0,1));h=np.where(inl>w,h,lerp(-7.5,h,k));h=np.where(inl<-6,-7.5,h)
lib=ctypes.CDLL('./asin.so');F=np.ctypeslib.ndpointer(np.float32,flags='C');lib.asin_.argtypes=[F,F,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_uint];lib.isil.argtypes=[F,F,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_float]
H=h.astype(np.float32).copy(order='C');m=((1-town)*sm(0,20,inl)*(.35+.65*sm(0,.3,t))).astype(np.float32).copy(order='C')
lib.isil(H,m,NX,NZ,10,3.0);h0=H.copy();lib.asin_(H,m,NX,NZ,230000,77)
# aşınma izleri dağda belirgin, ovada hafif; yamaçlar çoğunlukla yürünebilir, sivri kaya kuşakları kalır
kuv=(.3+.55*sm(.05,.45,t));H=(h0+(gaussian_filter(H,.7)-h0)*kuv).astype(np.float32).copy(order='C');kaya=sm(.12,.3,fbm(X,Z,85,91,3))*sm(.12,.4,t)
H2=H.copy();lib.isil(H2,m,NX,NZ,90,2.15);h=lerp(H2,H,kaya*.75).astype(float);h=lerp(gaussian_filter(h,1.1),h,.3+.5*kaya)+fbm(X,Z,24,101,3)*2.6*sm(.05,.3,t)
# şehir düzlükleri ve göller
for s in(1,-1):
    c=(axis(s*750.),s*750.);dd=np.hypot(X-c[0],(Z-c[1])*1.05);lvl=6+(s<0)*56;B_=s*Z-750;A_=s*X-abs(axis(750.));eg=B_/130*(4 if s<0 else 2.2)+(7*sm(72,94,B_)*sm(82,58,np.abs(A_)) if s<0 else 2*sm(66,82,B_)*sm(70,50,np.abs(A_)));h=lerp(lvl+eg*np.clip(1,0,1)+fbm(X,Z,90,71)*1.2,h,sm(146,196,dd))
GOL=(axis(455.)-105,470.,44.);BUZ=(axis(-470.)+95,-478.,40.)
r=np.hypot(X-GOL[0],Z-GOL[1])+fbm(X,Z,40,81)*14;h=lerp(np.minimum(h,-5),h,sm(GOL[2]-16,GOL[2]+22,r))
r2=np.hypot(X-BUZ[0],Z-BUZ[1])+fbm(X,Z,40,82)*12;bh=float(np.median(h[r2<30]));h=lerp(bh-1,h,sm(BUZ[2]-6,BUZ[2]+26,r2));buz=r2<BUZ[2]-7
# zirve düzlüğü
i=np.unravel_index(np.argmax(np.where(d<.3,h,-99)),h.shape);TEPE=(xs[i[1]],zs[i[0]]);th=h[i];r=np.hypot(X-TEPE[0],Z-TEPE[1]);h=lerp(th-1.5,h,sm(8,24,r));print('zirve',TEPE,th,'buz',bh)
# --- yollar: A* eğimi az olan yolu bulur, eski yolu paylaşmayı sever ---
ST=2;hs=lambda:gaussian_filter(h,1.2)[::ST,::ST]
used=np.zeros((NZ,NX));YOL=[]
nb=[(a,b) for a in range(-3,4) for b in range(-3,4) if (a or b) and np.gcd(a,b)==1]
def ast(a,b,g0=.26,share=.55,avoid=None):
    hh=hs();u=gaussian_filter(used,1.)[::ST,::ST];n,m_=hh.shape;S=(round((a[1]-Z0)/GS/ST),round((a[0]-X0)/GS/ST));E=(round((b[1]-Z0)/GS/ST),round((b[0]-X0)/GS/ST));G=np.full(hh.shape,1e18);P={};G[S]=0;Q=[(0,S)];il=inl[::ST,::ST];gw=(np.hypot(X-GOL[0],Z-GOL[1])<GOL[2]+10)[::ST,::ST]|(r2<BUZ[2]+4)[::ST,::ST]
    while Q:
        f,c=heapq.heappop(Q)
        if c==E:break
        if f>G[c]+np.hypot(c[0]-E[0],c[1]-E[1])*6*.5+1e-6:continue
        for dj,di in nb:
            e=(c[0]+dj,c[1]+di)
            if not(0<=e[0]<n and 0<=e[1]<m_) or il[e]<14 or gw[e]:continue
            L=np.hypot(dj,di)*6;gr=abs(hh[e]-hh[c])/L;mid=hh[(c[0]+e[0])//2,(c[1]+e[1])//2];kes=abs(mid-(hh[c]+hh[e])/2)/L
            cost=L*(1+(gr/g0)**2*1.1+(8*(gr/g0-1.35)**2 if gr>1.35*g0 else 0)+kes*3)*(share if u[e]>.12 else 1)
            if avoid is not None:cost*=1+avoid[e]
            q_=G[c]+cost
            if q_<G[e]:G[e]=q_;P[e]=c;heapq.heappush(Q,(q_+np.hypot(e[0]-E[0],e[1]-E[1])*6*.5,e))
    p=[E]
    while p[-1]!=S:p.append(P[p[-1]])
    p=np.array(p[::-1],float)[:,::-1]*ST*GS+[X0,Z0];return p
def H_(p):return map_coordinates(h,[(p[:,1]-Z0)/GS,(p[:,0]-X0)/GS],order=1)
def yol(ad,a,b,w,g0=.26,share=.55,kaz=1):
    global h
    p=ast(a,b,g0,share);p[0]=a;p[-1]=b
    s=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];n=int(s[-1]/2)+2;t=np.linspace(0,s[-1],n);p=np.stack([np.interp(t,s,p[:,k]) for k in(0,1)],1);e=p[[0,-1]].copy();p=gaussian_filter1d(p,4.5,axis=0,mode='nearest');p[0],p[-1]=e
    y0=H_(p);sab=map_coordinates(used,[(p[:,1]-Z0)/GS,(p[:,0]-X0)/GS],order=1)>.6;sab[[0,-1]]=True;y=y0.copy()
    for _ in range(260):y=np.where(sab,y0,gaussian_filter1d(y,1.6,mode='nearest')) # eski yola değen yerler sabit, arası eşit eğimle bağlanır
    # yolu araziye oy: düz taban, yumuşak kenar
    D=np.full(h.shape,1e9);T_=np.zeros(h.shape)
    for (px,pz),py in zip(p,y):
        i0,j0=int((px-X0)/GS),int((pz-Z0)/GS);R=7;sl=(slice(max(0,j0-R),j0+R+1),slice(max(0,i0-R),i0+R+1));dd=np.hypot(X[sl]-px,Z[sl]-pz);k=dd<D[sl];D[sl][k]=dd[k];T_[sl][k]=py
    on=used>.5;kk=sm(w*.5+1.2,w*.5+9,D);yeni=lerp(T_,h,kk);h=np.where(D<18,np.where(on,h,yeni),h);used[D<w*.5+1]=1
    gr=np.abs(np.diff(y))/2;print(ad,'uzunluk',round(s[-1]),'yükselti',round(y.min()),round(y.max()),'en dik %.2f'%gr.max());YOL.append(dict(ad=ad,w=w,p=np.c_[p,y][::2]))
A0=(axis(750.),640.);S0=(axis(-750.),-640.)
def P(al,ac):return(al*st+ac*ct,al*ct-ac*st)
AE=P(395,0);SE=P(-395,0);BAT=P(0,-228);DOG=P(0,232)
yol('ana yol alderon',A0,AE,7,.14);yol('ana yol siberia',S0,SE,7,.16)
yol('batı kıyı yolu',AE,SE,6.5,.16,.8) 
yol('doğu kıyı 1',AE,DOG,5,.2);yol('doğu kıyı 2',DOG,SE,5,.2)
def yuksek(x,z,R=45):
    k=np.hypot(X-x,Z-z)<R;j=np.argmax(np.where(k,h,-99));return(X.ravel()[j],Z.ravel()[j])
KD=yuksek(118,-122);KB=yuksek(-95,150);KG=yuksek(-150,-60);KO=yuksek(135,75)
for c in(KD,KB,KG,KO):
    j=int((c[1]-Z0)/GS),int((c[0]-X0)/GS);r=np.hypot(X-c[0],Z-c[1]);h=lerp(h[j]-1,h,sm(6,16,r))
yol('zirve alderon',AE,TEPE,4.2,.3,.7);yol('zirve siberia',SE,TEPE,4.2,.3,.7)
yol('kuzeybatı omuz',KB,TEPE,3.8,.32,.75);yol('kb iniş',AE,KB,3.8,.3,.8)
yol('doğu omuz',KO,TEPE,3.8,.32,.75);yol('doğu iniş',DOG,KO,3.8,.32,.8)
yol('gd omuz',KD,KO,3.8,.32,.8);yol('gd iniş',SE,KD,3.8,.32,.8)
yol('batı omuz',KG,KB,3.8,.32,.8);yol('batı iniş',SE,KG,3.8,.32,.8)
# --- şehirler: ev tabanları düzlenir ---
import plan
SEH=[]
def duz(x,z,a,w,d,pay=1.5,gec=9,kot=None):
    global h
    c,s_=np.cos(a),np.sin(a);dx,dz=X-x,Z-z;lx=np.abs(dx*c-dz*s_)-w/2-pay;lz=np.abs(dx*s_+dz*c)-d/2-pay;D=np.hypot(np.maximum(lx,0),np.maximum(lz,0));ic=(lx<0)&(lz<0)
    if kot is None:kot=float(map_coordinates(h,[[(z-Z0)/GS],[(x-X0)/GS]],order=1)[0])
    h=lerp(kot,h,sm(2.2,gec,D));return kot
SMASK=np.zeros((NZ,NX))
for P,ev,yon in plan.yap():
    s=P['s'];g=dict(s=s,cx=s*plan.CX,cz=s*750.,sok=[],mey=[],ev=[])
    for ad,w,L in P['sok']:
        q=plan.dunya(P,L);l=np.r_[0,np.cumsum(np.hypot(*np.diff(q,axis=0).T))];t=np.linspace(0,l[-1],int(l[-1]/4)+2);q=np.stack([np.interp(t,l,q[:,k]) for k in(0,1)],1);g['sok'].append([ad,w,q.round(2).tolist()])
        for x,z in q:SMASK=np.maximum(SMASK,1-sm(w*.5+1,w*.5+5,np.hypot(X-x,Z-z)))
    for m,R in P['mey']:x,z=plan.dunya(P,m)[0];g['mey'].append([float(x),float(z),R]);SMASK=np.maximum(SMASK,1-sm(R,R+4,np.hypot(X-x,Z-z)))
    x,z=plan.dunya(P,(yon['x'],yon['z']))[0];a=np.arctan2(s*np.sin(yon['a']),s*np.cos(yon['a']));kot=duz(x,z,a,yon['w'],yon['d'],5,14);g['yon']=[float(x),float(z),yon['w'],yon['d'],float(a),kot]
    # sokak boyunca pürüz giderilir
    h=lerp(h,gaussian_filter(h,2.2),SMASK*.9)
    for e in ev:
        x,z=plan.dunya(P,(e['x'],e['z']))[0];a=float(np.arctan2(s*np.sin(e['a']),s*np.cos(e['a'])));k=duz(x,z,a,e['w'],e['d'],.8,7);g['ev'].append([round(float(x),2),round(float(z),2),round(e['w'],2),round(e['d'],2),round(a,4),e['k'],round(k,3),e['sk']]);c,s_=np.cos(a),np.sin(a);dx,dz=X-x,Z-z;SMASK=np.maximum(SMASK,((np.abs(dx*c-dz*s_)<e['w']/2+2.5)&(np.abs(dx*s_+dz*c)<e['d']/2+2.5))*1.)
    c,s_=np.cos(g['yon'][4]),np.sin(g['yon'][4]);dx,dz=X-g['yon'][0],Z-g['yon'][1];SMASK=np.maximum(SMASK,((np.abs(dx*c-dz*s_)<yon['w']/2+4)&(np.abs(dx*s_+dz*c)<yon['d']/2+4))*1.);SEH.append(g)
# yol üstünde kalan dik basamakları yerel olarak yumuşat
for tur in range(40):
    kot=[]
    for y in YOL:
        p=y['p'][:,:2];n=np.stack([np.interp(np.arange(0,len(p)-1,.25),np.arange(len(p)),p[:,k]) for k in(0,1)],1);v=H_(n);g=np.abs(np.diff(v))/np.maximum(.2,np.hypot(*np.diff(n,axis=0).T));kot+=[tuple(q) for q,e in zip(n,g>.52) if e]
    if not kot:break
    W_=np.zeros_like(h)
    for q in kot:W_=np.maximum(W_,1-sm(4,13,np.hypot(X-q[0],Z-q[1])))
    h=h+(gaussian_filter(h,1.6)-h)*W_
print('basamak turu',tur,'kalan',len(kot))
for y in YOL:y['p'][:,2]=H_(y['p'][:,:2])
ob=dict(zirve=TEPE,KD=KD,KB=KB,KG=KG,KO=KO,gol=GOL,buz=BUZ,A0=A0,S0=S0)
np.savez('arazi.npz',h=h,used=used,inl=inl,buz=buz,town=town,smask=SMASK);json.dump(dict(yol=[dict(ad=y['ad'],w=y['w'],p=y['p'].round(2).tolist()) for y in YOL],seh=SEH,ob={k:[float(a) for a in v] for k,v in ob.items()}),open('yol.json','w'))
gx,gz=np.gradient(h,GS)[::-1];nn=np.dstack([-gx,np.ones_like(h),-gz]);nn/=np.linalg.norm(nn,axis=2,keepdims=True);L=np.clip(nn@np.array([.48,.6,.64]),0,1);im=np.where(h<-1.1,60,30+225*L**1.3).astype(np.uint8);im=cv2.applyColorMap(np.clip((h+8)*1.1,0,255).astype(np.uint8),cv2.COLORMAP_TERRAIN if hasattr(cv2,'COLORMAP_TERRAIN') else cv2.COLORMAP_SUMMER)*(im[...,None]/255.);im[used>.5]=im[used>.5]*.4+np.array([40,40,200])*.6;cv2.imwrite('a.png',cv2.resize(cv2.rotate(im.astype(np.uint8),cv2.ROTATE_90_CLOCKWISE),None,fx=2.4,fy=2.4,interpolation=cv2.INTER_CUBIC));print(h.max(),np.percentile(np.hypot(gx,gz)[d<.8],[50,80,95]))
