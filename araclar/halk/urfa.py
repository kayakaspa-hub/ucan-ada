# Urfa sivilleri: var olan iki sivil gövdesine yöresel giysi giydirir → halk-urfa.bin
# 0 günlük giysili erkek · 1 puşili, şalvarlı erkek · 2 uzun elbiseli, başörtülü kadın · 3 fistanlı, kadife yelekli, altın alınlıklı kadın
import sys,json,struct,numpy as np,cv2
sys.path.insert(0,'/home/claude/ucan-ada/araclar');sys.path.insert(0,'/home/claude/ucan-ada/araclar/halk')
from gor import oku,ciz
import ras
OY='/home/claude/carkci/ucan-ada/';h,o=oku(OY+'halk.bin')
class Y: # yeni parça toplayıcı
    def __init__(s,m):
        s.P=[m['P'].astype(float)];s.N=[m['nb'][:,:3]/127.];s.R=[m['nb'][:,3].astype(int)];s.C=[m['cb'][:,:3]/127.];s.I=[m['ix'].astype(int)];s.W=[m['w']/255.];s.near=[m['near'].astype(int)];s.far=[m['far'].astype(int)]
    n=property(lambda s:sum(map(len,s.P)))
    def kabuk(s,sat,ren,agir,n=22,dal=None,uz=2):
        """sat: satır listesi (y,rx,rz,cz,açık yarım açı°, arka sarkma, bölge, renk)"""
        P=[];C=[];R=[];b=s.n
        for i,(y,rx,rz,cz,ac,sark,r,c) in enumerate(sat):
            a0=np.radians(ac);a=np.linspace(a0,2*np.pi-a0,n+1);k=(1-np.cos(a))/2
            d=1+(dal(i,a) if dal else 0);P.append(np.stack([np.sin(a)*rx*d,y-sark*k**2,cz+np.cos(a)*rz*d],1));C+=[c]*(n+1);R+=[r]*(n+1)
        P=np.concatenate(P);T=[];F=[];m=n+1
        for j in range(len(sat)-1):
            for i in range(n):q=j*m+i;T+=[(q,q+m,q+1),(q+1,q+m,q+m+1)]
        st=list(range(0,len(sat),uz))+([len(sat)-1] if (len(sat)-1)%uz else [])
        for u,v in zip(st,st[1:]):
            for i in range(0,n,2):a,b_,c,d=u*m+i,u*m+i+2,v*m+i,v*m+i+2;F+=[(a,c,b_),(b_,c,d)]
        T=np.array(T);N=ras.normals(P,T)
        if (N*(P-P.mean(0))).sum()<0:T=T[:,::-1];F=[f[::-1] for f in F];N=-N
        I,W=agir(P);s.P.append(P);s.N.append(N);s.R.append(np.array(R));s.C.append(np.array(C,float));s.I.append(I);s.W.append(W);s.near.append(T+b);s.far.append(np.array(F)+b)
    def bitir(s):
        P,N,R,C,I,W=[np.concatenate(q) for q in(s.P,s.N,s.R,s.C,s.I,s.W)];nr,fr=np.concatenate(s.near),np.concatenate(s.far);u=np.unique(np.concatenate([nr.ravel(),fr.ravel()]));mp=np.zeros(len(P),int);mp[u]=np.arange(len(u))
        P,N,R,C,I,W=[q[u] for q in(P,N,R,C,I,W)];w=np.round(W*255).astype(int);w[np.arange(len(w)),w.argmax(1)]+=255-w.sum(1)
        return dict(P=P,nb=np.hstack([np.round(N*127).clip(-127,127),R[:,None]]).astype(np.int8),cb=np.hstack([np.round(C*127).clip(0,255),0*R[:,None]]).astype(np.uint8),ix=I.astype(np.uint8),w=w.astype(np.uint8),near=mp[nr].astype(np.uint16),far=mp[fr].astype(np.uint16))
def ag(*l):
    """[(kemik dizisi, ağırlık dizisi)…] → 4'lü"""
    I=np.stack([np.broadcast_to(a,l[-1][1].shape) for a,_ in l],1);W=np.stack([w for _,w in l],1);k=4-I.shape[1];return np.hstack([I,np.zeros((len(I),k),int)]),np.hstack([W,np.zeros((len(I),k))])
sm=lambda a,b,x:(lambda t:t*t*(3-2*t))(np.clip((x-a)/(b-a),0,1))
def bas_agir(cy):
    def f(P):y=P[:,1]-cy;a=sm(-.24,-.13,y);b=(1-a)*sm(-.36,-.2,y);return ag((5,a),(4,b),(3,1-a-b))
    return f
def etek_agir(ust,diz):
    def f(P):
        y=P[:,1];k=1-sm(ust-.45,ust-.02,y);L=sm(-.17,.17,P[:,0]);b=(1-sm(diz-.22,diz+.18,y))*.55
        return ag((0,1-k),(14,k*L*(1-b)+0),(17,k*(1-L)*(1-b)),(15,k*b*L),) if 0 else _e(k,L,b)
    def _e(k,L,b):
        sol=L>=.5;A=np.stack([1-k,k*L*(1-b),k*(1-L)*(1-b),k*b],1);I=np.stack([0*sol,0*sol+14,0*sol+17,np.where(sol,15,18)],1);return I,A/A.sum(1,keepdims=True)
    return f
def at(m,kos):
    for q in('near','far'):
        t=m[q];m[q]=t[~kos[t].any(1)]
def erkek(gel):
    m={k:v.copy() for k,v in o[0].items()};P=m['P'];d=m['ix'][np.arange(len(P)),m['w'].argmax(1)];r=m['nb'][:,3];C=(0,2.35,.075)
    bs=d==5;yr=np.hypot(P[:,0]/1.0,(P[:,2]-.09));renk=m['cb'][:,:3]/127.;at(m,bs&((yr>.185)|(P[:,1]>2.462)))
    # kahverengi saç → koyu
    sac=bs&(renk[:,0]<.62)&(renk[:,0]>renk[:,2]*1.5);m['cb'][sac,:3]=(renk[sac]*np.array([.28,.3,.4])*127).astype(np.uint8)
    if not gel:
        m['nb'][(r==0)&np.isin(d,(2,3,6,7,8,10,11,12))&(renk.min(1)>.6),3]=0
        y=Y(m);H=(.055,.045,.04);y.kabuk([(2.515,.01,.012,.06,0,0,0,H),(2.505,.06,.07,.06,0,0,0,H),(2.475,.105,.125,.063,0,0,0,H),(2.43,.128,.152,.062,24,0,0,H),(2.38,.131,.153,.058,62,.0,0,H),(2.32,.129,.148,.05,88,0,0,H),(2.26,.118,.13,.03,112,0,0,H)],0,lambda P:ag((5,np.ones(len(P)))),16);return y.bitir()
    # şalvar: baldır ve uyluk genişler
    for s,B in((1,(14,15)),(-1,(17,18))):
        q=np.isin(d,B)&(r==2);yy=P[q,1];cx=np.interp(yy,[.12,.7,1.3],[.27,.23,.15])*s;cz=np.interp(yy,[.12,.7,1.3],[-.01,.0,.03]);k=np.interp(yy,[.1,.17,.3,.6,1.,1.35],[1.02,1.15,1.42,1.6,1.42,1.12]);P[q,0]=cx+(P[q,0]-cx)*k;P[q,2]=cz+(P[q,2]-cz)*k
    # koyu yelek üstte kalsın: kol dışındaki gövde bölgesi rb yerine ra (yelek), şalvar rb
    y=Y(m);b=(1,1,1);dl=lambda i,a:.045*np.sin(a*9)*min(1,i/2)
    y.kabuk([(1.34,.23,.165,.0,0,0,2,b),(1.2,.29,.205,.0,0,0,2,b),(1.0,.35,.235,.0,0,0,2,b),(.8,.385,.245,.0,0,0,2,b),(.62,.38,.225,-.01,0,0,2,b),(.53,.33,.18,-.02,0,0,2,(.75,.75,.75))],0,etek_agir(1.34,.62),24,dl)
    # puşi: alında dolama, boyunda sarma, sırtta uç
    y.kabuk([(2.535,.01,.012,.06,0,0,3,b),(2.525,.07,.08,.06,0,0,3,b),(2.49,.118,.138,.062,0,0,3,b),(2.462,.142,.17,.066,0,0,3,b),(2.44,.152,.18,.066,0,.02,3,b),(2.41,.15,.176,.064,0,.03,3,b),(2.395,.138,.158,.06,12,.03,3,(.7,.7,.7)),(2.37,.146,.162,.055,44,.02,3,b),(2.3,.148,.165,.045,50,0,3,b),(2.22,.142,.16,.035,44,0,3,b),(2.17,.14,.165,.04,20,0,3,(.85,.85,.85)),(2.14,.155,.185,.045,0,.0,3,b),(2.08,.2,.2,.03,0,.03,3,b),(2.02,.245,.205,.015,0,.12,3,b),(1.98,.25,.2,.005,0,.26,3,(.85,.85,.85))],0,bas_agir(2.35),24,lambda i,a:(.03*np.sin(a*7+i)+.02*np.sin(a*4-i*2))*(i>2))
    return y.bitir()
def kadin(gel):
    m={k:v.copy() for k,v in o[1].items()};P=m['P'];d=m['ix'][np.arange(len(P)),m['w'].argmax(1)];r=m['nb'][:,3]
    at(m,np.isin(d,(0,14,17))&(P[:,1]<1.24));renk=m['cb'][:,:3]/127.;at(m,(d==5)&((P[:,1]>2.27)|(P[:,2]<-.07)));b=(1,1,1);al=(1.15,.82,.3)
    if gel: # kadife yelek rb renginde
        m['nb'][(r==1)&np.isin(d,(1,2,3))&(np.abs(P[:,0])<.235)&((np.abs(P[:,0])>.045)|(P[:,2]<.05)),3]=2
    ay=m['ix'][:,0];ayk=np.isin(d,(16,19))&(r==0);m['cb'][ayk,:3]=(np.array([.12,.08,.07])*127).astype(np.uint8)
    y=Y(m);dl=lambda i,a:.05*np.sin(a*11+.5)*min(1,i/4);E=[(1.33,.175,.135,.02,0,0,1,b),(1.24,.205,.165,.02,0,0,1,b),(1.08,.265,.215,.02,0,0,1,b),(.86,.31,.25,.02,0,0,1,b),(.62,.345,.285,.015,0,0,1,b),(.4,.375,.315,.01,0,0,1,b)]
    E+=[(.32,.385,.325,.01,0,0,1,b),(.315,.386,.326,.01,0,0,0,al),(.285,.39,.33,.01,0,0,0,al),(.28,.39,.33,.01,0,0,1,b),(.2,.4,.34,.01,0,0,1,b),(.195,.4,.34,.01,0,0,0,al),(.14,.405,.345,.01,0,0,0,al),(.135,.4,.34,.01,0,0,1,(.6,.6,.6)),(.1,.405,.345,.01,0,0,1,(.6,.6,.6))] if gel else [(.24,.39,.33,.01,0,0,1,b),(.1,.4,.34,.01,0,0,1,(.85,.85,.85))]
    y.kabuk(E,0,etek_agir(1.33,.5),26,dl)
    k=[(1.37,.17,.135,.02,0,0,0,al),(1.36,.19,.152,.02,0,0,0,al),(1.29,.2,.162,.02,0,0,0,al),(1.28,.17,.135,.02,0,0,0,al)]
    if gel:y.kabuk(k,0,lambda P:ag((0,np.ones(len(P)))),16)
    c=2.2;B=[(2.375,.01,.012,.05,0,0,3,b),(2.365,.06,.07,.05,0,0,3,b),(2.335,.105,.122,.052,0,0,3,b),(2.29,.128,.148,.052,0,0,3,b),(2.262,.132,.152,.05,20,0,3,b),(2.22,.133,.152,.045,42,0,3,b),(2.15,.13,.15,.038,46,0,3,b),(2.08,.122,.142,.03,36,0,3,b),(2.03,.125,.15,.035,14,0,3,b),(1.99,.145,.168,.035,0,.02,3,b),(1.92,.21,.19,.025,0,.05,3,b),(1.85,.255,.2,.02,0,.16 if not gel else .3,3,b),(1.82,.262,.2,.012,0,.24 if not gel else .5,3,(.8,.8,.8))]
    y.kabuk(B,0,bas_agir(2.2),24,lambda i,a:.022*np.sin(a*6+i*.8)*(i>7))
    if gel:y.kabuk([(2.3,.1,.12,.05,0,0,0,al),(2.299,.136,.156,.052,0,0,0,al),(2.272,.139,.159,.052,0,0,0,al),(2.27,.1,.12,.05,0,0,0,al)],0,lambda P:ag((5,np.ones(len(P)))),18)
    return y.bitir()
M=[erkek(0),erkek(1),kadin(0),kadin(1)];poz=[0,0,1,1];parca=[];bas=[]
def yaz(a):b=a.tobytes();parca.append(b+b'\0'*(-len(b)%4))
for m,p in zip(M,poz):
    lo=m['P'].min(0);sc=(m['P'].max(0)-lo).max()/65535;bas.append(dict(v=len(m['P']),i=int(m['near'].size),f=int(m['far'].size),lo=lo.tolist(),s=sc,poz=p))
    yaz(np.round((m['P']-lo)/sc).astype('<u2'))
    for k in('nb','cb','ix','w'):yaz(m[k])
    yaz(m['near']);yaz(m['far'])
hd=json.dumps(dict(m=bas)).encode();hd+=b' '*(-len(hd)%4);open(OY+'halk-urfa.bin','wb').write(struct.pack('<I',len(hd))+hd+b''.join(parca))
print([(b['v'],b['i']//3,b['f']//3) for b in bas],sum(map(len,parca))//1024,'KB')
REN=[((.62,.64,.68),(.09,.13,.22),(.5,.5,.5)),((.12,.12,.13),(.33,.29,.24),(.42,.27,.72)),((.25,.3,.38),(.2,.2,.2),(.75,.7,.62)),((.5,.09,.2),(.1,.06,.2),(.85,.84,.8))]
for m,p in zip(M,poz):m['K']=o[p]['K']
S=lambda k,y,f=0:np.hstack([ciz(m,k,y,a,b,620,f,c) for m,(a,b,c) in zip(M,REN)])
cv2.imwrite('/tmp/s.png',np.vstack([np.hstack([S(44,.35),S(6,1.2)]),np.hstack([S(44,3.5),S(84,.7,1)])]))
