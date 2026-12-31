# Urfa City (ayrı oyun): yalnız Şanlıurfa, çevresi bozkır. ../urfa/uret.py'den türedi; eski dünya verisi gürültü ve ağaç ölçüsü için okunur, x<576 kesilip atılır.
import numpy as np,struct,json,heapq,math,cv2,sys
from scipy.ndimage import gaussian_filter,distance_transform_edt,map_coordinates
from yol import Y
b=open('../urfa/eski-dunya.bin','rb').read();hn=struct.unpack('<I',b[:4])[0];D=json.loads(b[4:4+hn]);NX0,NZ,GS,X0,Z0=D['nx'],D['nz'],3.0,D['x0'],D['z0']
at=4+hn;old=np.frombuffer(b,'<u2',NX0*NZ,at).reshape(NZ,NX0)/200-20;at+=NX0*NZ*2
def liste(n):
    global at
    x=np.frombuffer(b,'<u2',n,at).copy();z=np.frombuffer(b,'<u2',n,at+n*2).copy();q=np.frombuffer(b,np.uint8,n*4,at+n*4).reshape(4,n).copy();at+=n*8;return x,z,q
AG=liste(D['ag']);KY=liste(D['ky']);YU=np.frombuffer(b,np.uint8,NX0*NZ,at).reshape(NZ,NX0)
# kuzeye büyütme (Karaköprü): KZ satır eklenir; eski dünyanın ve Urfa'nın arazisi aynı kalır
KZ=192;Z0E,NZE=Z0,NZ;AG,KY=[(L_[0],np.round((L_[1]/34+KZ*GS)*26).astype('<u2'),L_[2]) for L_ in(AG,KY)];eskiH=old
old=np.vstack([np.full((KZ,NX0),-7.5),old]);YU=np.vstack([np.full((KZ,NX0),255,np.uint8),YU]);NZ+=KZ;Z0-=KZ*GS
def kuzgur(r_,n,o,t):
    k=int(KZ*GS/o)+3;return np.vstack([np.random.default_rng(t+500).normal(size=(k,n.shape[1])),n]),k
NX=NX0+624;K=1.643;XU=640.
gx=X0+np.arange(NX)*GS;gz=Z0+np.arange(NZ)*GS;X,Z=np.meshgrid(gx,gz)
W=lambda p:(XU+(p[0]-290)*K,(p[1]-429)*K)
cl=lambda t:np.clip(t,0,1)
def sm(a,b,x):t=cl((x-a)/(b-a));return t*t*(3-2*t)
rng=np.random.default_rng(11)
def gur(olc,tohum):
    r=np.random.default_rng(tohum);a,k=kuzgur(r,r.normal(size=(int(NZE*GS/olc)+4,int(NX*GS/olc)+4)),olc,tohum);return map_coordinates(a,[(Z-Z0E)/olc+1+k,(X-X0)/olc+1],order=3,mode='nearest')
# ---------- arazi ----------
def g(x,y,a,b_,h,r=0):
    u0,v0=W((x,y));c,s=math.cos(r),math.sin(r);dx,dz=X-u0,Z-v0;u=dx*c+dz*s;v=-dx*s+dz*c;return h*np.exp(-(u/(a*K))**2-(v/(b_*K))**2)
E=9+1.45*(g(330,640,130,120,46)+g(300,480,95,110,30)+g(430,700,110,70,22)+g(480,630,90,45,14)+g(330,240,90,90,16)+g(620,90,130,70,14)+g(690,400,70,110,7)+g(1010,95,150,60,11)-g(1150,650,260,170,3))
E+=gur(150,1)*1.5+gur(60,2)*.7+gur(24,3)*.18*(1+np.clip((E-12)/12,0,3))
# eski kıyıdan doğuya: bozkır düzlüğü, dışta deniz
kiyi=np.array([X0+GS*(np.flatnonzero(r>-1.2)[-1] if (r>-1.2).any() else 200) for r in eskiH]);kiyi=gaussian_filter(kiyi,6);kiyi=np.r_[np.full(KZ,kiyi[0]),kiyi][:,None]
kon=np.hypot(np.maximum(0,np.abs(Z)-560)/1.0,np.maximum(0,X-2130)/1.0)+gur(170,5)*16+gur(60,6)*6   # dış kıyı biçimi
kara=1-sm(150,245,kon)
eskiKar=1-sm(700,800,np.abs(Z))
duzluk=5.5+gur(210,7)*2.4+gur(70,8)*.8+sm(-60,-420,Z)*sm(620,250,X)*6
gecis=sm(470,760,X);N=duzluk*(1-gecis)+E*gecis
N=N+5*sm(-760,-1350,Z)+24*np.exp(-((X-1835)/62)**2-((Z+1140)/85)**2)
kon2=np.hypot(np.maximum(0,np.maximum(1110-X,X-1825)),np.maximum(0,np.maximum(-1415-Z,Z+600)))+gur(170,5)*16+gur(60,6)*6
N=-7.5+(N+7.5)*np.maximum(np.minimum(kara,1-sm(690,850,np.abs(Z)-gur(150,9)*20)),1-sm(25,95,kon2))
A=np.full((NZ,NX),-7.5);A[:,:NX0]=old
m=sm(-70,25,X-kiyi);Nm=-7.5+(N+7.5)*m;k=2.2
H=np.where(m>0,np.logaddexp(A/k,Nm/k)*k-np.where(np.minimum(A,Nm)<-6,0,0),A)
H=np.where(np.abs(H-np.maximum(A,Nm))<1.6,H,np.maximum(A,Nm));H=np.maximum(H-(H-A<.02)*0,-7.5)
H[(m<=0)&(X<=576)]=A[(m<=0)&(X<=576)]
# ---------- Gölbaşı: düz park, kale kayalığı, hendek, merdiven (balikli.js ile aynı ölçüler) ----------
PY=8.5
PARK=[(1072,131),(1150,131),(1200,134.5),(1240,141.5),(1290,142),(1290,250),(1050,250),(1044,235),(1044,190),(1052,176),(1067,156)]
KALE=[(996,296),(1040,289),(1112,283),(1172,280),(1218,287),(1214,331),(1122,322),(1098,320),(1082,331),(1003,333),(988,315)]
MER=[(1122,249),(1146,262),(1178,276),(1180,288)]
def isaretli(P):
    q=np.array(P,float);d=np.full(X.shape,1e9);ic=np.zeros(X.shape,bool)
    for i in range(len(q)):
        a,b_=q[i],q[(i+1)%len(q)];e=b_-a;t=np.clip(((X-a[0])*e[0]+(Z-a[1])*e[1])/(e@e),0,1);d=np.minimum(d,np.hypot(X-a[0]-t*e[0],Z-a[1]-t*e[1]))
        ic^=((a[1]>Z)!=(b_[1]>Z))&(X<(b_[0]-a[0])*(Z-a[1])/(b_[1]-a[1]+1e-9)+a[0])
    return np.where(ic,-d,d)
dP,dK=isaretli(PARK),isaretli(KALE)
def hat(P):
    q=np.array(P,float);d=np.full(X.shape,1e9);s_=np.zeros(X.shape);L=0
    for i in range(len(q)-1):
        a,b_=q[i],q[i+1];e=b_-a;l=np.hypot(*e);t=np.clip(((X-a[0])*e[0]+(Z-a[1])*e[1])/(l*l),0,1);n=np.hypot(X-a[0]-t*e[0],Z-a[1]-t*e[1]);y_=n<d;d=np.where(y_,n,d);s_=np.where(y_,L+t*l,s_);L+=l
    return d,s_,L
dM,sM,LM=hat(MER)
plat=PY+24.5+8*sm(1190,1000,X)
tume=gur(26,31)*.7+gur(12,32)*.25+3.2*np.exp(-((X-1092)/20)**2-((Z-306)/11)**2)+2*np.exp(-((X-1035)/18)**2-((Z-312)/10)**2)
guney=np.maximum(sm(300,322,Z+(X-1110)*.02)*sm(-8,6,dK),np.maximum(sm(1000,985,X),sm(1212,1224,X)*sm(286,300,Z)))
def alan(H,ince=False):
    h=PY+(H-PY)*sm(2,34 if ince else 46,dP)
    # güney ve batı sırtı: hendeğin dış kıyısı kaleden biraz alçak
    sirt=plat-4-9*sm(1040,1215,X)-np.maximum(dK-9,0)*.33
    h=np.maximum(h,np.where(dK<90,h+(np.maximum(sirt,h)-h)*guney,h))
    # kuzey yamacı: kayalık, parka iner
    kay=PY+(plat-6-PY)*(1-sm(-1,31,dK))+(gur(9,33)*1.3+gur(4.5,34)*.5)*sm(33,20,dK)*sm(-2,5,dK)
    h=h*guney+(np.maximum(h,kay))*(1-guney)
    if ince:
        hen=guney*sm(.2,1.6,dK)*(1-sm(8.4,10.5,dK));h=h*(1-hen)+(plat-17+gur(7,35)*.5)*hen
    h=np.where(dK<-.6,plat+tume*sm(-1,-7,dK),h)
    if ince:
        w=1-sm(3.2,8.5,dM);y=PY+(PY+24.5+.6-PY)*np.clip((sM-5)/(LM-14),0,1);w=np.where(dP<0,0,w);w=np.where(dK<-3,w*sm(-14,-5,dK),w);h=h*(1-w)+y*w
        h=np.where(dP<-3.2,PY-3.4,h)
    return h
KT=sm(-690,-745,Z) # kuzeyde kale çevresinin taban yüksekliği uygulanmaz, kıyı doğal kalır
H=alan(H)*(1-KT)+H*KT
OTEL=[(1483,-642),(1505,-646),(1515,-637),(1518,-604),(1504,-573),(1466,-573),(1470,-626)];OY=11.;dO=isaretli(OTEL);dA=np.hypot(X-1431,Z+630)-15
H=OY+(H-OY)*sm(1,30,dO)
# ---------- yollar ----------
def cr(p,ad=2.0):
    q=[np.array(a,float) for a in p];o=[]
    for i in range(len(q)-1):
        a,b_,c,d=q[max(0,i-1)],q[i],q[i+1],q[min(len(q)-1,i+2)]
        if i==0:a=2*b_-c
        if i==len(q)-2:d=2*c-b_
        L=np.linalg.norm(c-b_);n=max(2,int(L/ad));t0,t1=(c-a)*.36,(d-b_)*.36
        # uçlarda aşırı salınımı önle
        for v in(t0,t1):
            l=np.linalg.norm(v)
            if l>L*.9:v*=L*.9/l
        for j in range(n):
            t=j/n;o.append((2*t**3-3*t*t+1)*b_+(t**3-2*t*t+t)*t0+(-2*t**3+3*t*t)*c+(t**3-t*t)*t1)
    o.append(q[-1]);return np.array(o)
GEN={'ana':23.,'cadde':11.5,'sokak':8.5,'eski':5.6}
yol=[{'ad':a,'t':t,'w':GEN[t],'v':[W(q) for q in p]} for a,t,p in Y]
# bağlantı yolları: eğimi az tutan en kısa yol
def bul(bas,son,cekim=None):
    s=4;h=gaussian_filter(H,3)[::s,::s];nz,nx=h.shape;f=lambda p:(int(round((p[1]-Z0)/GS/s)),int(round((p[0]-X0)/GS/s)));a,c=f(bas),f(son);G={a:0};P={};q=[(0,a)];C=GS*s
    while q:
        v,i=heapq.heappop(q)
        if i==c:break
        if v>G[i]+1e-6:continue
        for dj in range(-2,3):
            for di in range(-2,3):
                if not dj and not di or abs(dj)==2 and abs(di)in(0,2) or abs(di)==2 and abs(dj)in(0,2):continue
                j=(i[0]+dj,i[1]+di)
                if not(0<=j[0]<nz and 0<=j[1]<nx) or h[j]<2.2:continue
                L=math.hypot(dj,di)*C;e=abs(h[j]-h[i])/L;w=v+L*(1+(e/.09)**2+(40 if e>.24 else 0))+0.0
                if w<G.get(j,1e18):G[j]=w;P[j]=i;heapq.heappush(q,(w,j))
    r=[c]
    while r[-1]!=a:r.append(P[r[-1]])
    r=[(X0+i[1]*C,Z0+i[0]*C) for i in r[::-1]];r=np.array(r);r[0]=bas;r[-1]=son
    r=np.column_stack([gaussian_filter(r[:,0],2.2,mode='nearest'),gaussian_filter(r[:,1],2.2,mode='nearest')]);r[0]=bas;r[-1]=son
    return [tuple(q) for q in r[::4]]+([tuple(r[-1])] if (len(r)-1)%4 else [])
for y in yol:y['p']=cr(y['v'])
# ara sokakların uçları en yakın yolun çizgisine oturur
import yol as _Y
_na=len(_Y._A);_ek=[y for y in yol if y['t']=='sokak' and not y['ad']][-_na:]
for y in _ek:
    v=[tuple(map(float,q)) for q in y['v']]
    for u in(0,-1):
        q=min((p for o in yol if o is not y and o['t']!='eski' for p in o['p']),key=lambda p:math.hypot(p[0]-v[u][0],p[1]-v[u][1]));d_=math.hypot(q[0]-v[u][0],q[1]-v[u][1]);assert d_<22,(v[u],q)
        v[u]=(float(q[0]),float(q[1]))
    y['v']=v;y['p']=cr(v)
# ---------- Karaköprü yolları ----------
for a_,t_,p_ in _Y.KKY:
    v=[tuple(map(float,q)) for q in p_]
    if a_ in('Haliliye Bulvarı','Karaköprü Bulvarı','Karşıyaka Caddesi','AVM Girişi'):u_=0 if a_=='AVM Girişi' else -1;v[u_]=tuple(map(float,min((p for o in yol if (not o.get('kk') or a_[0]=='K' and a_[3]=='ş' or u_==0) and not o.get('bag') for p in o['p']),key=lambda p:math.hypot(p[0]-v[u_][0],p[1]-v[u_][1]))))
    yol.append({'ad':a_,'t':t_,'w':GEN[t_],'v':v,'p':cr(v),'kk':1,**({'tek':1} if a_=='AVM Girişi' else {})})
# ---------- dönel kavşaklar ve kavşaklar ----------
DK=[(807,13.5),(548,501),(866,645),(562,299),(737,212),(807,205),(1168,250),(442,318),(925,573),(1068,190)]
donel=[]
for q in DK:
    x,z=W(q);bu=any(y['t']=='ana' and np.min(np.hypot(*(y['p']-(x,z)).T))<4 for y in yol);donel.append([x,z,26. if bu else 19.5,11. if bu else 8.5])
for x,z in(_Y.KJ,_Y.KN,_Y.KD):donel.append([x,z,26. if (x,z)!=_Y.KD else 19.5,11. if (x,z)!=_Y.KD else 8.5])
kav=[]
def ekle(x,z,w):
    for d in donel:
        if math.hypot(d[0]-x,d[1]-z)<d[2]+3:return
    for k_ in kav:
        if math.hypot(k_[0]-x,k_[1]-z)<14:k_[2]=max(k_[2],w);return
    kav.append([x,z,w])
def kes(a,b_):
    r=[]
    for i in range(0,len(a)-1):
        p,q=a[i],a[i+1];d=q-p;s=b_[1:]-b_[:-1];e=b_[:-1]-p;c=d[0]*s[:,1]-d[1]*s[:,0]
        with np.errstate(all='ignore'):t=(e[:,0]*s[:,1]-e[:,1]*s[:,0])/c;u_=(e[:,0]*d[1]-e[:,1]*d[0])/c
        for j in np.flatnonzero((t>=0)&(t<=1)&(u_>=0)&(u_<=1)):r.append(p+d*t[j])
    return r
for i,a in enumerate(yol):
    for j,c in enumerate(yol):
        if j==i:continue
        for uc in(a['p'][0],a['p'][-1]):
            if np.min(np.hypot(*(c['p']-uc).T))<3:
                bag=(np.hypot(*(c['p'][0]-uc))<3 or np.hypot(*(c['p'][-1]-uc))<3) and (a.get('bag') or c.get('bag'))
                if not bag:ekle(*uc,max(a['w'],c['w']))
        if j>i:
            if a.get('bag') or c.get('bag'):continue
            for q in kes(a['p'],c['p']):ekle(*q,max(a['w'],c['w']))
print('kavşak',len(kav),'dönel',len(donel))
# ---------- yolun altındaki arazi ----------
R=gaussian_filter(H,16/GS);R2=gaussian_filter(H,34/GS);R=R2*.65+R*.35
for x,z,r,_ in donel:
    d=np.hypot(X-x,Z-z);c=R[int(round((z-Z0)/GS)),int(round((x-X0)/GS))];R=c+(R-c)*sm(r-2,r+30,d)
oku=lambda F,p:map_coordinates(F,[(p[:,1]-Z0)/GS,(p[:,0]-X0)/GS],order=1,mode='nearest')
# her yolun boy kesiti yumuşatılır; kavşaklarda ortak yükseklik
best=np.full(H.shape,1e9);hed=np.zeros(H.shape);kenar=np.full(H.shape,1e9)
for y in yol:
    p=y['p'];L=np.r_[0,np.cumsum(np.hypot(*np.diff(p,axis=0).T))];h=oku(R,p);y['h']=h;y['L']=L
for y in yol:
    p,h=y['p'],y['h'];hw=y['w']/2
    ii=np.round((p-(X0,Z0))/GS).astype(int);R_=int((hw+24)/GS)+1
    x0,x1=max(0,ii[:,0].min()-R_),min(NX,ii[:,0].max()+R_+1);z0,z1=max(0,ii[:,1].min()-R_),min(NZ,ii[:,1].max()+R_+1)
    from scipy.spatial import cKDTree
    q=np.column_stack([X[z0:z1,x0:x1].ravel(),Z[z0:z1,x0:x1].ravel()]);d,i=cKDTree(p).query(q,distance_upper_bound=hw+26);ok=np.isfinite(d);i=np.minimum(i,len(p)-1)
    d=np.where(ok,d-hw,1e9).reshape(z1-z0,-1);hh=h[i].reshape(d.shape);S_=(slice(z0,z1),slice(x0,x1));y_=d<best[S_]
    best[S_]=np.where(y_,d,best[S_]);hed[S_]=np.where(y_,hh,hed[S_])
for x,z,r,_ in donel:
    d=np.hypot(X-x,Z-z)-r;c=R[int(round((z-Z0)/GS)),int(round((x-X0)/GS))];y_=d<best;hed=np.where(y_,c,hed);best=np.minimum(best,d)
bas=np.array([(-43,-604),(43,604)]);kr=np.minimum(np.hypot(X+43,Z+604),np.hypot(X-43,Z-604));guc=sm(4,40,kr)
hed_=gaussian_filter(np.where(best<30,hed,H),.6)
w=(1-sm(3.5,23,best))*guc;H2=H*(1-w)+hed_*w
a=sm(2.5,10,best);H2=H2*(1-a)+(alan(H2,True)*(1-KT)+H2*KT)*a
a=1-sm(.5,7,dO);a=np.where(dO<.5,1,a*sm(0,4,best));H2=H2*(1-a)+OY*a
MEY=[]
for ad,x0,x1,z0,z1 in(('han',1282.5,1317,86,118.5),('bedesten',1283,1315.5,121,131),('ulu',1281.5,1312,-31,14),('avm',1536,1662,-826,-742),('kpark',1572,1632,-1258,-1200),('kcami',1607,1651,-1152,-1108),('saha',1692,1742,-1147,-1113)):
    d=np.maximum(np.maximum(x0-X,X-x1),np.maximum(z0-Z,Z-z1));y=float(np.median(H2[(np.abs(d)<2.5)&(best>-2)]));a=(1-sm(.3,3.5,d))*sm(-.5,1.5,best);H2=H2*(1-a)+y*a;MEY.append([ad,x0,x1,z0,z1,round(y,2)])
print(MEY);print('otel kenarı yola',[round(float(v),1) for v in best[np.abs(dO)<1.2][::9]],'yol yüksekliği',round(float(H2[(best<0)&(dO<14)].min()),1),round(float(H2[(best<0)&(dO<14)].max()),1))
print('park çevresi',[round(float(v),1) for v in H2[(np.abs(dP)<1.6)][::25]])
# denetim: eğimler
for y in yol:
    h=oku(H2,y['p']);n=5;e=np.abs(h[n:]-h[:-n])/np.maximum(1,y['L'][n:]-y['L'][:-n]);print('%-28s %5d u  eğim en çok %.2f  yükseklik %.0f–%.0f'%(y['ad'] or '-',y['L'][-1],e.max(),h.min(),h.max()))
H2=np.clip(H2,-7.5,300)
# ---------- deniz yok: kıyının dışı bozkıra dönüşür, harita kenarında düz bir yüksekliğe iner ----------
from scipy.ndimage import distance_transform_edt as _dt
dz_=_dt(H2>1.5)*GS
boz=9.5+gur(260,71)*3.2+gur(95,72)*1.5+gur(30,73)*.35+16*np.exp(-((X-820)/150)**2-((Z+900)/170)**2)+13*np.exp(-((X-2180)/170)**2-((Z+1050)/210)**2)+11*np.exp(-((X-2150)/160)**2-((Z-560)/170)**2)+9*np.exp(-((X-800)/130)**2-((Z-620)/150)**2)
boz=np.maximum(boz,5.5)
w=(1-sm(25,130,dz_));w=np.where(H2<=1.5,1.,w);w=w*np.maximum(sm(3,30,best),(H2<0)*1.);H2=H2+(np.maximum(H2,boz)-H2)*w
H2=np.where(H2<2,boz,H2)
# keskin birleşimler yumuşar (yollardan ve yapılardan uzakta)
y_=gaussian_filter(H2,5);w=sm(20,50,best)*(1-sm(110,190,dz_));H2=H2*(1-w)+y_*w
# kalenin yatay çizgisinde kalan basamak
w=sm(1236,1270,X)*(1-sm(26,60,np.abs(Z-296)))*sm(8,24,best);H2=H2*(1-w)+gaussian_filter(H2,11)*w
# harita kenarı: yumuşak bir boy kesit; dışarıdaki tepeler (dunya.js) bu kesitin 48 birimlik düğümlerine bağlanır
from scipy.ndimage import gaussian_filter1d as _g1
_c0=NX0-1;_n=16
def _dug(a):
    k=np.arange(0,len(a),_n);return np.interp(np.arange(len(a)),k,a[k])
_top,_alt=H2[12],H2[-13];_sol,_sag=H2[:,_c0+10],H2[:,-13]
P_=[(_g1(_top,16)[None,:]*np.ones((NZ,1)),Z+1512),(_g1(_alt,16)[None,:]*np.ones((NZ,1)),936-Z),(_g1(_sol,16)[:,None]*np.ones((1,NX)),X-576),(_g1(_sag,16)[:,None]*np.ones((1,NX)),2448-X)]
_a=sum(p/(np.maximum(d,0)+6)**2 for p,d in P_);_b=sum(1/(np.maximum(d,0)+6)**2 for p,d in P_);KB=_a/_b
ke=np.minimum(np.minimum(X-576,2448-X),np.minimum(Z+1512,936-Z));w=(1-sm(3,75,ke))*np.maximum(sm(6,30,best),(ke<6)*1.);H2=H2*(1-w)+KB*w
H2[0,_c0:]=_dug(H2[0,_c0:]);H2[-1,_c0:]=_dug(H2[-1,_c0:]);H2[:,_c0]=_dug(H2[:,_c0]);H2[:,-1]=_dug(H2[:,-1])
# ---------- eski şehrin evleri: sokak boyunca bitişik, sonra ada içleri ----------
rg=np.random.default_rng(63);YAPI=[(a[1]-.6,a[2]+.6,a[3]-.6,a[4]+.6) for a in MEY];EV=[];HUC_={}
bok=lambda x,z:float(map_coordinates(best,[[(z-Z0)/GS],[(x-X0)/GS]],order=1,mode='nearest')[0]);yuk=lambda x,z:float(map_coordinates(H2,[[(z-Z0)/GS],[(x-X0)/GS]],order=1,mode='nearest')[0])
def bolgede(x,z):
    if not(1160<x<1470 and -150<z<336):return False
    if z>143 and x<1297:return False
    if z>170 and x>1352-(z-170)*.05:return False
    if x<1290 and z>120+(x-1200)*.1 and x<1262:return False
    return True
def kose(x,z,a,w,d):
    c,s_=math.cos(a),math.sin(a);return [(x+i*w/2*c+j*d/2*s_,z-i*w/2*s_+j*d/2*c) for i,j in((-1,-1),(1,-1),(1,1),(-1,1))]
def ayri(A,B):
    for P in(A,B):
        for i in(0,1):
            nx,nz=P[i+1][1]-P[i][1],P[i][0]-P[i+1][0];a=[p[0]*nx+p[1]*nz for p in A];b_=[p[0]*nx+p[1]*nz for p in B];l=math.hypot(nx,nz)*.04
            if max(a)<=min(b_)+l or max(b_)<=min(a)+l:return True
    return False
def sigar(x,z,a,w,d,pay):
    K_=kose(x,z,a,w,d)
    if not all(bolgede(*p) for p in K_):return None
    for i in range(4):
        for t in(0,.25,.5,.75):
            q=(K_[i][0]+(K_[(i+1)%4][0]-K_[i][0])*t,K_[i][1]+(K_[(i+1)%4][1]-K_[i][1])*t)
            if bok(*q)<pay:return None
            if any(q[0]>u[0] and q[0]<u[1] and q[1]>u[2] and q[1]<u[3] for u in YAPI):return None
    for u in YAPI:
        if not ayri(K_,[(u[0],u[2]),(u[1],u[2]),(u[1],u[3]),(u[0],u[3])]):return None
    k=(int(x//14),int(z//14))
    for i in(-1,0,1):
        for j in(-1,0,1):
            for e in HUC_.get((k[0]+i,k[1]+j),()):
                if not ayri(K_,e):return None
    return K_
def koy(x,z,a,w,d,kat,tip,pay):
    K_=sigar(x,z,a,w,d,pay)
    if K_ is None:return False
    HUC_.setdefault((int(x//14),int(z//14)),[]).append(K_);h=[yuk(*p) for p in K_]
    if max(h)-min(h)>(3.4 if tip<4 else 6):HUC_[(int(x//14),int(z//14))].pop();return False
    c,s_=math.cos(a),math.sin(a);on=yuk(x+d/2*s_,z+d/2*c);EV.append([round(x,2),round(z,2),round(a,3),round(w,2),round(d,2),kat,tip,round(min(h),2),round(on,2)]);return True
# Balıklıgöl–Abide arasının yerleşimi yayımlandığı gibi korunur (ilk üretimi git geçmişinde: v19)
_s=json.load(open('sabit-yerlesim.json'))
def geri(l):
    o=[]
    for e in l:
        K_=kose(e[0],e[1],e[2],e[3],e[4])
        if min(bok(*p) for p in K_)<-.6:continue
        h=[yuk(*p) for p in K_];c,s_=math.cos(e[2]),math.sin(e[2]);o.append(e[:7]+[round(min(h),2),round(yuk(e[0]+e[4]/2*s_,e[1]+e[4]/2*c),2)]);HUC_.setdefault((int(e[0]//14),int(e[1]//14)),[]).append(K_)
    return o
ESKEV,ESKAPT=geri(_s['ev']),geri(_s['apt']);print('korunan',len(ESKEV),len(_s['ev']),len(ESKAPT),len(_s['apt']))
# ---------- ana caddelerin apartmanları (Balıklıgöl → Abide) ----------
ESK=len(EV);rg=np.random.default_rng(911);LOT=[(1483,-642),(1505,-646),(1515,-637),(1518,-604),(1504,-573),(1466,-573),(1470,-626)]
def polU(P,x,z):
    ic=False;d=1e9
    for i in range(len(P)):
        a,b=P[i],P[i-1];e,f=b[0]-a[0],b[1]-a[1];t=max(0,min(1,((x-a[0])*e+(z-a[1])*f)/(e*e+f*f)));d=min(d,math.hypot(x-a[0]-e*t,z-a[1]-f*t))
        if (a[1]>z)!=(b[1]>z) and x<e*(z-a[1])/f+a[0]:ic=not ic
    return -d if ic else d
CAMI=(1402,-238,17.);PARKK=(1250,-317,18.)
def abol(x,z):
    if polU(LOT,x,z)<4 or math.hypot(x-1431,z+630)<19 or math.hypot(x-CAMI[0],z-CAMI[1])<CAMI[2] or math.hypot(x-PARKK[0],z-PARKK[1])<PARKK[2]:return False
    if z>-152:return False
    if z<-560 and not 1290<x<1640:return False
    return 1150<x<1660 and z>-760 and not(x>1560 and z>-300) and not (x<1290 and z<-420)
# ---------- Karaköprü yerleşimi ----------
EV=[];rg=np.random.default_rng(6363)
def bolgede(x,z):
    if z>-690 or z<-1475 or x<1290 or x>1840:return False
    if z>-745 and x<1640:return False
    if x<1462 and z>-1040:return False
    return yuk(x,z)>3
YAPI+=[(a[1]-2,a[2]+2,a[3]-2,a[4]+2) for a in MEY if a[0] in('avm','kpark','kcami','saha')]+[(1622,1636,-1112,-1086)]
def apt2(kos):
    for y in yol:
        if y['t'] not in kos or not y.get('kk') or y.get('tek'):continue
        p,L=y['p'],y['L'];kw={'ana':3.4,'cadde':2.7,'sokak':1.7}[y['t']]
        for yn in(1,-1):
            s_=rg.uniform(0,3)
            while s_<L[-1]:
                x=np.interp(s_,L,p[:,0]);z=np.interp(s_,L,p[:,1]);tx=np.interp(s_+4,L,p[:,0])-np.interp(s_-4,L,p[:,0]);tz=np.interp(s_+4,L,p[:,1])-np.interp(s_-4,L,p[:,1]);l=math.hypot(tx,tz) or 1;nx,nz=-tz/l*yn,tx/l*yn;ol=0
                for w in(3.2*int(rg.integers(5,8)),12.8,9.6):
                    for d in(rg.uniform(11,14),9):
                        o=y['w']/2+kw+d/2;u=rg.random();kat=int(rg.integers(7,12)) if y['t']=='ana' else int(rg.integers(5,9)) if y['t']=='cadde' else int(rg.integers(5,8));tip=6 if y['t']=='ana' and u<.2 else 4 if y['t']!='sokak' else 5
                        if koy(x+nx*o,z+nz*o,math.atan2(-nx,-nz),w,d,kat,tip,min(kw-.5,2.2)):ol=w;break
                    if ol:break
                s_+=ol+(rg.uniform(2,5) if rg.random()<.45 else rg.uniform(7,15)) if ol else 2.4
apt2(('ana',));apt2(('cadde',));apt2(('sokak',));n2=len(EV);KULE=[]
for _ in range(9000):
    x,z=rg.uniform(1300,1830),rg.uniform(-1470,-700)
    if not bolgede(x,z) or not 19<bok(x,z)<75 or any(math.hypot(x-k_[0],z-k_[1])<31 for k_ in KULE):continue
    q=min(yol,key=lambda y:np.min(np.hypot(*(y['p']-(x,z)).T)));i=int(np.argmin(np.hypot(*(q['p']-(x,z)).T)));t_=q['p'][min(len(q['p'])-1,i+1)]-q['p'][max(0,i-1)];a=math.atan2(q['p'][i][0]-x,q['p'][i][1]-z)
    if koy(x,z,a,16,16,int(rg.integers(9,15)),7,5):KULE.append((x,z))
KAG=[]
for x,z in KULE:
    for j in range(4):
        a=rg.uniform(0,6.28);u,v=x+math.sin(a)*rg.uniform(13,17),z+math.cos(a)*rg.uniform(13,17)
        if bok(u,v)>4 and all(ayri([(u-1.5,v-1.5),(u+1.5,v-1.5),(u+1.5,v+1.5),(u-1.5,v+1.5)],k_) for i in(-1,0,1) for j_ in(-1,0,1) for k_ in HUC_.get((int(u//14)+i,int(v//14)+j_),())):KAG.append([round(u,1),round(v,1),int(rg.integers(0,7)),round(rg.uniform(.6,.95),2)])
KEV=EV;EV=ESKEV;APT=ESKAPT+KEV;print('karaköprü cadde',n2,'kule',len(KULE),'ağaç',len(KAG))
# ---------- renk ----------
def boya(x0,z0,w,h,px,eski=None):
    """görünen zemin: bozkır toprağı, kuru ot, kızıl Harran toprağı, kaya, kıyı kumu, asfalt izi"""
    gxx=x0+(np.arange(w)+.5)*px;gzz=z0+(np.arange(h)+.5)*px;P,Q=np.meshgrid(gxx,gzz);al=lambda F,o=1:map_coordinates(F,[(Q-Z0)/GS,(P-X0)/GS],order=o,mode='nearest').astype(np.float32)
    def nz(o,t):
        r=np.random.default_rng(t);a=r.normal(size=(int(h*px/o)+5,int(w*px/o)+5));a,k=kuzgur(0,np.random.default_rng(t).normal(size=(int(1900/o)+5,int(3100/o)+5)),o,t);return map_coordinates(a,[(Q-Z0E)/o+1+k,(P-X0)/o+1],order=3,mode='nearest').astype(np.float32)
    hh=al(H2);gy,gx_=np.gradient(gaussian_filter(H2,.8),GS);eg=al(np.hypot(gx_,gy));b_=al(best)
    n1,n2,n3,n4=nz(120,21),nz(38,22),nz(11,23),nz(3.2,24)
    kar=lambda a,b,t:a*(1-t[...,None])+np.array(b)*t[...,None]
    c=np.ones((h,w,3),np.float32)*np.array([.60,.525,.385]);c=kar(c,[.545,.505,.335],cl(.5+n1*.4+n2*.35)*.75)
    c=kar(c,[.60,.495,.365],sm(1250,1900,P)*cl(.55+n2*.5)*.85);c=kar(c,[.50,.47,.30],cl(n2*.6+n3*.35-.25)*.7);c=kar(c,[.66,.60,.47],cl(n3*.5-n1*.3-.35)*.6)
    c=kar(c,[.62,.555,.44],sm(.22,.5,eg));c=kar(c,[.70,.62,.47],1-sm(-1.2,1.6,hh));c=kar(c,[.42,.43,.36],1-sm(-3,-1.6,hh))
    p_,k_,m_=al(dP),al(dK),al(dM);c=kar(c,[.30,.385,.175],(1-sm(-3,4,np.minimum(al(dA),al(dO)-6)))*(.92+n3*.1))
    ye=(1-sm(-2,20,p_))*np.where(Q>246,1-sm(0,1.3,eg-.25)*.6,1);ye=np.maximum(ye,.8*(1-sm(8,30,k_))*(1-sm(.5,1.1,eg))*(Q<284)*(k_>2));c=kar(c,[.30,.385,.175],cl(ye*(.95+n3*.12)))
    c=kar(c,[.66,.575,.40],(1-sm(-3,0,k_))*.85);c=kar(c,[.60,.47,.27],(k_<-2)*cl(.4+n3*.4+n2*.3)*.6);c=kar(c,[.63,.555,.445],sm(.55,1.1,eg)*(k_<40));c=kar(c,[.70,.63,.51],(1-sm(2.4,4.2,m_))*(p_>0))
    c*=(1+n4*.035+n3*.03)[...,None];sh=1+np.clip((al(gx_)+al(gy))*.35,-.22,.2);c*=sh[...,None];c=kar(c,[.16,.365,.425],1-sm(-6,-2.6,hh))
    eb=sm(1155,1180,P)*(1-sm(1455,1485,P))*sm(-165,-140,Q)*(1-sm(325,345,Q));eb=np.where((Q>140)&(P<1296),0,eb);eb=np.where((Q>185)&(P>1352),0,eb);c=kar(c,[.57,.51,.42],eb*.75)
    kb=sm(1150,1185,P)*(1-sm(1590,1650,P))*sm(-770,-745,Q)*(1-sm(-170,-140,Q));kb=np.where((Q<-420)&(P<1290),0,kb);kb=np.where((Q>-300)&(P>1560),0,kb);c=kar(c,[.50,.475,.43],kb*(1-sm(16,32,b_))*.78)
    # Karaköprü: yapı araları beton grisi, kulelerin çevresi çim
    km=np.full(P.shape,99.,np.float32);yes=np.full(P.shape,99.,np.float32)
    for e_ in KEV:
        i0,i1=int((e_[0]-40-x0)/px),int((e_[0]+40-x0)/px);j0,j1=int((e_[1]-40-z0)/px),int((e_[1]+40-z0)/px)
        if i1<1 or j1<1 or i0>=w or j0>=h:continue
        S_=(slice(max(0,j0),j1),slice(max(0,i0),i1));d_=np.hypot(P[S_]-e_[0],Q[S_]-e_[1]);km[S_]=np.minimum(km[S_],d_)
        if e_[6]==7:yes[S_]=np.minimum(yes[S_],d_)
    c=kar(c,[.50,.485,.455],(1-sm(14,32,km))*.8);c=kar(c,[.31,.40,.19],(1-sm(17.5,19,yes+n3*.6))*(.9+n3*.1));c=kar(c,[.55,.53,.49],(1-sm(10.8,11.6,yes)))
    for m_ in MEY:
        if m_[0] in('avm','kcami'):c=kar(c,[.42,.42,.42] if m_[0]=='avm' else [.60,.56,.48],(1-sm(-1,1,np.maximum(np.maximum(m_[1]-P,P-m_[2]),np.maximum(m_[3]-Q,Q-m_[4])))))
        if m_[0] in('kpark','saha'):c=kar(c,[.30,.41,.18],(1-sm(-1,2,np.maximum(np.maximum(m_[1]-P,P-m_[2]),np.maximum(m_[3]-Q,Q-m_[4]))))*(.92+n3*.1))
    c=kar(c,[.55,.485,.385],(1-sm(1.2,6,b_))*.8)
    return c,b_
def asfalt(c,x0,z0,px):
    S_=4;d=np.zeros(c.shape[:2],np.uint8);f=lambda q:np.int32(np.round((np.asarray(q)-(x0,z0))/px*16))
    for y in yol:
      if y['t']!='eski':cv2.polylines(d,[f(y['p']).reshape(-1,1,2)],False,255,max(1,int(round(y['w']/px))),cv2.LINE_AA,4)
    for x,z,r,ri in donel:
        q=f((x,z));cv2.circle(d,tuple(int(v) for v in q),int(r/px*16),255,-1,cv2.LINE_AA,4)
    a=(d/255.)[...,None];c=c*(1-a)+np.array([.165,.17,.178])*a
    for x,z,r,ri in donel:
        m=np.zeros(c.shape[:2],np.uint8);cv2.circle(m,tuple(int(v) for v in f((x,z))),int(ri/px*16),255,-1,cv2.LINE_AA,4);c=c*(1-m[...,None]/255.)+np.array([.47,.50,.30])*(m[...,None]/255.)
    return c
XE=576.;PX=1872/2048
c,_=boya(XE,Z0,2048,2678,PX);c=asfalt(c,XE,Z0,PX);yeni=(np.clip(c,0,1)*255).astype(np.uint8)
cv2.imwrite('urfa-zemin.webp',yeni[...,::-1],[cv2.IMWRITE_WEBP_QUALITY,84])
# ---------- dünya dosyası: yola düşen ağaç ve kayalar çıkar ----------
def sec(L,pay):
    x=L[0]/50+X0;zz=L[1]/26+Z0;d=map_coordinates(best,[(zz-Z0)/GS,(x-X0)/GS],order=1,mode='nearest');k=d>pay;print('ağaç/kaya',len(k),'kalan',k.sum());return L[0][k],L[1][k],L[2][:,k]
AG=sec(AG,3.2);KY=sec(KY,3.5)
def evsiz(L,pay):
    x=L[0]/50+X0;zz=L[1]/26+Z0;k=np.ones(len(x),bool);E=np.array([[e[0],e[1],math.hypot(e[3],e[4])/2] for e in EV+APT]);
    for i in np.where((x>1140)&(x<1670)&(zz>-770)&(zz<350))[0]:
        k[i]=(np.hypot(E[:,0]-x[i],E[:,1]-zz[i])>E[:,2]+pay).all() and not any(m[1]-3<x[i]<m[2]+3 and m[3]-3<zz[i]<m[4]+3 for m in MEY)
    print('evden ayıklanan',(~k).sum());return L[0][k],L[1][k],L[2][:,k]
AG=evsiz(AG,1.6);KY=evsiz(KY,1.);D['ag'],D['ky'],D['nx'],D['nx0'],D['nz'],D['z0'],D['kz']=len(AG[0]),len(KY[0]),NX,NX0,NZ,Z0,KZ
q=np.round((H2+20)*200).clip(0,65535).astype('<u2');yu=np.full((NZ,NX),255,np.uint8);yu[:,:NX0]=YU;yu=np.minimum(yu,np.clip(np.maximum(best,0)*8,0,255)).astype(np.uint8)
# ağın yolları: kavşak ve dönel kavşak düğümleriyle
ag=[];AGE=[]
for y in yol:
    p,L=y['p'],y['L'];ks=[]
    for x,zz,w_ in kav:
        d=np.hypot(*(p-(x,zz)).T);i=int(d.argmin())
        if d[i]<4:ks.append((L[i],x,zz))
    s_=np.arange(0,L[-1],9.);n=[(v,np.interp(v,L,p[:,0]),np.interp(v,L,p[:,1])) for v in list(s_)+[L[-1]] if all(abs(v-k_[0])>4 for k_ in ks)]+ks;n.sort();par=[[]]
    for v,x,zz in n:
        if any(math.hypot(x-d[0],zz-d[1])<(d[2]+d[3])/2+1 for d in donel):
            if par[-1]:par.append([])
        else:par[-1].append([round(float(x),1),round(float(zz),1)])
    # parça uçlarını halkaya bağla
    for a in par:
        if len(a)<1:continue
        for u in(0,-1):
            for d in donel:
                rm=(d[2]+d[3])/2;l=math.hypot(a[u][0]-d[0],a[u][1]-d[1])
                if l<rm+12:
                    t=[round(d[0]+(a[u][0]-d[0])/l*rm,1),round(d[1]+(a[u][1]-d[1])/l*rm,1)]
                    if u==0:a.insert(0,t)
                    else:a.append(t)
                    break
        if len(a)>1:
            if y['t']=='eski':AGE.append(len(ag))
            ag.append(a)
for d in donel:
    rm=(d[2]+d[3])/2;n=max(10,int(6.283*rm/6));ag.append([[round(d[0]+rm*math.sin(i/n*6.2832),1),round(d[1]+rm*math.cos(i/n*6.2832),1)] for i in range(n)]+[[round(d[0],1),round(d[1]+rm,1)]])
def kes(L):
    x=L[0]/50+X0;k=x>582;return np.round((x[k]-576)*30).astype('<u2'),L[1][k],L[2][:,k]
_r=np.random.default_rng(77);_E=np.array([[e[0],e[1]] for e in EV+APT])
def serp(n,bo,tur):
    o=[[],[],[]]
    while len(o[0])<n:
        x,zz=_r.uniform(600,2430),_r.uniform(-1490,915)
        if 1040<x<1300 and 110<zz<345 or bok(x,zz)<14 or np.hypot(_E[:,0]-x,_E[:,1]-zz).min()<26 or gur_(x,zz)<_r.uniform(-.3,1.1):continue
        if 960<x<1230 and 270<zz<345 or 1400<x<1530 and -670<zz<-560 or any(m[1]-8<x<m[2]+8 and m[3]-8<zz<m[4]+8 for m in MEY) or 1380<x<1425 and -262<zz<-215 or 1228<x<1272 and -340<zz<-295:continue
        o[0].append(x);o[1].append(zz);o[2].append([tur[int(_r.integers(len(tur)))],int(_r.uniform(*bo)),int(_r.integers(256)),int(_r.integers(256))])
    return np.round((np.array(o[0])-576)*30).astype('<u2'),np.round((np.array(o[1])-Z0)*26).astype('<u2'),np.array(o[2],np.uint8).T
_g=gaussian_filter(np.random.default_rng(5).normal(size=H2.shape),14);_g/=_g.std();gur_=lambda x,zz:_g[int((zz-Z0)/GS),int((x-X0)/GS)]
AG,KY=serp(420,(48,88),[4,5,4]),serp(260,(30,130),[0,1,2]);D={'ag':len(AG[0]),'ky':len(KY[0]),'nx':NX-NX0+1,'nz':NZ,'gs':GS,'x0':576.,'z0':Z0};print(D)
hd=json.dumps(D,ensure_ascii=False,separators=(',',':')).encode();hd+=b' '*((-(4+len(hd)))%4)
_c=NX0-1;q=q[:,_c:];yu=yu[:,_c:]
def yaz(L):
    n=len(L[0]);return L[0].astype('<u2').tobytes()+L[1].astype('<u2').tobytes()+L[2].tobytes()
top=struct.pack('<I',len(hd))+hd+q.tobytes()+yaz(AG)+yaz(KY)+yu.tobytes();open('dunya.bin','wb').write(top)
def sade(p,n=2):
    r=[[round(float(a),1),round(float(b_),1)] for a,b_ in p[::n]];return r+([[round(float(p[-1][0]),1),round(float(p[-1][1]),1)]] if (len(p)-1)%n else [])
json.dump({'yol':[{'ad':y['ad'],'t':y['t'],'w':y['w'],'p':sade(y['p']),**({'tap':1} if y.get('tap') else {}),**({'bag':1} if y.get('bag') else {}),**({'tek':1} if y.get('tek') else {}),**({'kk':1} if y.get('kk') else {})} for y in yol],'donel':[[round(v,1) for v in d] for d in donel],'kav':[[round(float(v),1) for v in k_] for k_ in kav],'ag':ag,'age':AGE,'ev':EV,'mey':MEY},open('urfa.json','w'),ensure_ascii=False,separators=(',',':'))
V_=json.load(open('urfa.json'));KL=[];YY=[];ZB=[];LM=[];AK=[];AE=np.array([[e[0],e[1]] for e in APT+EV])
for yi,y in enumerate(V_['yol']):
    if y['t'] not in('ana','cadde') or y.get('bag'):continue
    P=np.array(y['p']);n=len(P);D_=np.array([P[min(n-1,i+1)]-P[max(0,i-1)] for i in range(n)]);D_/=np.hypot(*D_.T)[:,None]+1e-9
    ic=np.array([(1060<x<1640 and -745<z<138 or z<-690 and x>1280) and np.hypot(*(AE-(x,z)).T).min()<30 or y['ad']=='Gap Bulvarı' and z<-712 for x,z in P]);LL=np.concatenate([[0],np.cumsum(np.hypot(*np.diff(P,axis=0).T))])
    for s in(1,-1):
        iy=lambda o:P+np.stack([-D_[:,1],D_[:,0]],1)*(y['w']/2+o)*s
        kw=1.7 if y['t']=='cadde' else 3.2
        A_,B_=iy(-.05),iy(kw);bos=np.array([bok(*q)>kw-.9 and bok(*a)>-.6 for q,a in zip(B_,A_)])&ic;i=0
        kws=np.full(n,kw)
        if y['t']=='cadde':kws=np.where(P[:,1]<-150,2.6,1.7);B_=P+np.stack([-D_[:,1],D_[:,0]],1)*(y['w']/2+kws)[:,None]*s
        while i<n:
            if not bos[i]:i+=1;continue
            j=i
            while j+1<n and bos[j+1]:j+=1
            if j-i>1:KL.append([[round(float(v),2) for v in(*A_[k],*B_[k])] for k in range(i,j+1)])
            i=j+1
        M_=iy(1.0 if y['t']=='cadde' else 1.6);i=0
        while i<n:
            if not ic[i]:i+=1;continue
            j=i
            while j+1<n and ic[j+1]:j+=1
            if j-i>3:YY.append([[round(float(a),1),round(float(b),1)] for a,b in M_[i:j+1] if not any(math.hypot(a-d[0],b-d[1])<d[2]+1.2 for d in V_['donel'])])
            i=j+1
        for q in np.arange(12 if s>0 else 30,LL[-1],36.):
            i=int(np.searchsorted(LL,q)) if q<LL[-1] else n-1
            if i<n and bos[i]:c=iy(.55)[i];LM.append([round(float(c[0]),2),round(float(c[1]),2),round(math.atan2(-D_[i][1]*-s,D_[i][0]*-s),3)])
    # yaya geçitleri ve refüj ağaçları
    kv=lambda x,z,p:any(math.hypot(x-k[0],z-k[1])<k[2]*.62+p for k in V_['kav']) or any(math.hypot(x-d[0],z-d[1])<d[2]+p for d in V_['donel'])
    son=-60
    for i in range(2,n-2):
        x,z=P[i]
        if ic[i] and not kv(x,z,5) and LL[i]-son>85:son=LL[i];ZB.append([round(float(x),1),round(float(z),1),round(math.atan2(*D_[i]),3),y['w']])
    if y['t']=='ana':
        for q in np.arange(9,LL[-1],17.):
            x,z=np.interp(q,LL,P[:,0]),np.interp(q,LL,P[:,1])
            if 1000<x<1900 and -1480<z<240 and not kv(x,z,9) and not any(math.hypot(x-b[0],z-b[1])<7 for b in ZB):AK.append([round(float(x),1),round(float(z),1)])
V_.update(apt=APT,kal=KL,yaya=[y for y in YY if len(y)>2],zeb=ZB,lam=LM,ref=AK,cami=CAMI,parkk=PARKK,kag=KAG);json.dump(V_,open('urfa.json','w'),ensure_ascii=False,separators=(',',':'));print('kaldırım',len(KL),'yaya',len(YY),'geçit',len(ZB),'lamba',len(LM),'refüj ağacı',len(AK))
import os
for f in('dunya.bin','urfa-zemin.webp','urfa.json'):print(f,os.path.getsize(f)//1024,'KB')
0 and cv2.imwrite('/tmp/boya.png',np.hstack([cv2.resize(z[...,::-1],(576,936)),cv2.resize(yeni[...,::-1],(936,936))]))
np.save('/tmp/h2.npy',H2);im=np.clip((H2+8)/90,0,1)*255;c=cv2.applyColorMap(im.astype(np.uint8),cv2.COLORMAP_TURBO);gy,gx_=np.gradient(H2);sh=np.clip(1+(gx_+gy)*.35,.4,1.5);c=np.clip(c*sh[...,None],0,255).astype(np.uint8);c[H2<-1.7]=(120,80,30);c[best<0]=(20,20,20)
for q in kav:cv2.circle(c,(int((q[0]-X0)/GS),int((q[1]-Z0)/GS)),4,(255,255,255),1)
for q in donel:cv2.circle(c,(int((q[0]-X0)/GS),int((q[1]-Z0)/GS)),8,(0,255,0),2)
cv2.imwrite('/tmp/urfa.png',cv2.resize(c,None,fx=1.6,fy=1.6))
