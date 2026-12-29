# Şehir planları. Yerel eksen: a sağa, b arkaya (dağdan uzağa). Dünya: x=cx+s*a, z=cz+s*b
import numpy as np
CX=220*np.sin(np.pi*750/800)
def yay(p,n=4):
    p=np.array(p,float)
    for _ in range(n):
        q=[p[0]]
        for a,b in zip(p[:-1],p[1:]):q+=[a*.75+b*.25,a*.25+b*.75]
        p=np.array(q+[p[-1]])
    return p
def cember(c,r,n=28):return np.array([[c[0]+r*np.sin(t),c[1]+r*np.cos(t)] for t in np.linspace(0,2*np.pi,n+1)])
ALD=dict(s=1,cap={0:4,1:4,2:3},sok=[
 ('Bulvar',10,np.array([[0,-122],[0,-34]])),('Bulvar',10,np.array([[0,14],[0,88]])),('Çeşme Meydanı',8,cember((0,-10),23)),
 ('Çınar Sokağı',6.5,np.array([[-108,-66],[0,-66],[108,-66]])),('Pazar Sokağı',6.5,yay([[-120,48],[-60,44],[0,44],[60,44],[118,50]],2)),
 ('Batı Sokağı',6,yay([[-68,-66],[-72,-20],[-70,44]],2)),('Doğu Sokağı',6,yay([[70,-66],[74,-10],[66,44]],2)),('Göl Yolu',6,yay([[-24,-10],[-50,-8],[-72,-12],[-122,-22]],2)),('Bahçe Sokağı',6,yay([[24,-10],[72,-12],[124,-4]],2))],
 mey=[((0,-10),19),((0,100),17)],yon=((0,124),46,26))
SIB=dict(s=-1,cap={0:6},sok=[
 ('Ana Cadde',9,yay([[0,-122],[-10,-92],[-34,-62],[-30,-28],[4,2],[14,34],[2,64],[0,96]],3)),('Demirci Sokağı',6,yay([[-34,-62],[-70,-66],[-116,-48]],2)),
 ('Çam Sokağı',6,yay([[-28,-40],[20,-58],[64,-72],[106,-70]],2)),('Balıkçı Sokağı',6,yay([[0,0],[-44,4],[-84,-4],[-124,10]],2)),('Kuyu Sokağı',6,yay([[8,10],[50,-6],[92,-14],[124,-2]],2)),
 ('Oduncu Sokağı',6,yay([[13,38],[-30,44],[-78,40],[-108,58]],2)),('Kışla Sokağı',6,yay([[12,44],[56,42],[88,34],[116,48]],2))],
 mey=[((3,6),17),((0,96),16)],yon=((0,122),42,28))
def dunya(P,p):p=np.atleast_2d(np.array(p,float));return np.stack([P['s']*(CX+p[:,0]),P['s']*(750+p[:,1])],1)
def obb_kos(e):
    c,s=np.cos(e['a']),np.sin(e['a']);o=[]
    for i,j in((-1,-1),(1,-1),(1,1),(-1,1)):lx,lz=i*e['w']/2,j*e['d']/2;o.append((e['x']+lx*c+lz*s,e['z']-lx*s+lz*c))
    return np.array(o)
def kesis(A,B,pay):
    for P in(A,B):
        for i in range(2):
            n=P[i+1]-P[i];n=n/np.linalg.norm(n);a=A@n;b=B@n
            if a.max()+pay<b.min() or b.max()+pay<a.min():return False
    return True
def segD(q,L):
    L=np.asarray(L);a,b=L[:-1],L[1:];d=b-a;t=np.clip(((q-a)*d).sum(1)/np.maximum(1e-9,(d*d).sum(1)),0,1);return np.hypot(*(q-a-d*t[:,None]).T).min()
def yerlestir(P,n,tohum,boy):
    r=np.random.default_rng(tohum);ev=[]
    (ya,yb),yw,yd=P['yon'];yon=dict(x=ya,z=yb,w=yw,d=yd,a=np.pi)
    aday=[]
    for k,(ad,w,L) in enumerate(P['sok']):
        s=np.r_[0,np.cumsum(np.hypot(*np.diff(L,axis=0).T))]
        for yan in(1,-1):
            t=8+r.uniform(0,5)
            while t<s[-1]-5:
                i=min(len(L)-2,np.searchsorted(s,t,'right')-1);d=(L[i+1]-L[i])/max(1e-9,s[i+1]-s[i]);q=L[i]+d*(t-s[i]);nn=np.array([d[1],-d[0]])*yan;aday.append((k,q,nn,w));t+=4
    r.shuffle(aday);
    boyl=list(boy);r.shuffle(boyl)
    for k,q,nn,w in aday:
        if len(ev)>=n:break
        if sum(o['sk']==k for o in ev)>=P['cap'].get(k,4):continue
        W,D,K=boyl[len(ev)%len(boyl)];W*=1.18;D*=1.18;geri=w/2+r.uniform(1.2,2.6);c=q+nn*(geri+D/2);e=dict(x=c[0],z=c[1],w=W,d=D,a=float(np.arctan2(-nn[0],-nn[1])),k=K,sk=k)
        A=obb_kos(e)
        if np.abs(A[:,1]).max()>118 or np.hypot(*c)>133 or A[:,1].min()<-106:continue
        if kesis(A,obb_kos(yon),7) or any(kesis(A,obb_kos(o),2.6) for o in ev):continue
        if any(np.hypot(*(np.array(m)-c))<R+max(W,D)*.55 for m,R in P['mey']):continue
        kot=False
        for ad,w2,L in P['sok']:
            for a1,a2 in zip(A,np.roll(A,-1,0)):
                for t in np.linspace(0,1,6):
                    if segD(a1+(a2-a1)*t,L)<w2/2+.7:kot=True;break
                if kot:break
            if kot:break
        if kot:continue
        ev.append(e)
    return ev,yon
# (genişlik, derinlik, kat)
BA=[(13,11,2),(10,12,3),(16,12,2),(11,10,1),(14,13,3),(9.5,11,3),(18,12,2),(12,12,2),(10.5,13,4),(15,11,1),(12.5,10.5,2),(20,13,3)]
BS=[(12,10,1),(14,12,2),(10,11,2),(17,12,2),(9,10,3),(13,13,3),(11,9.5,1),(15,11,1),(12,14,2),(19,12,2),(10.5,10.5,4),(14,10,2)]
def yap():
    o=[]
    for P,n,t,b in((ALD,24,5,BA),(SIB,23,14,BS)):
        ev,yon=yerlestir(P,n,t,b);o.append((P,ev,yon));print('ev',len(ev),'sokak',len(set(k[0] for k in P['sok'])))
    return o
if __name__=='__main__':
    import cv2
    ims=[]
    for P,ev,yon in yap():
        im=np.full((560,560,3),(70,120,140),np.uint8);f=lambda q:np.round((np.asarray(q)+[140,140])*2).astype(int)
        for ad,w,L in P['sok']:cv2.polylines(im,[f(L)],False,(190,190,190),int(w*2))
        for m,R in P['mey']:cv2.circle(im,tuple(int(v) for v in f(m)),R*2,(200,200,170),-1)
        for e in ev+[yon]:
            cv2.fillPoly(im,[f(obb_kos(e))],(40,40,150) if e is not yon else (30,30,30));c=np.array([e['x'],e['z']]);d=np.array([np.sin(e['a']),np.cos(e['a'])]);cv2.line(im,tuple(int(v) for v in f(c)),tuple(int(v) for v in f(c+d*e['d']/2)),(0,255,255),2)
        ims.append(im)
    cv2.imwrite('plan.png',np.hstack(ims))
