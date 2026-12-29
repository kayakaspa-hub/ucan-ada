import numpy as np,json,struct,cv2,subprocess,sys
from scipy.spatial.transform import Rotation as Ro
from scipy.spatial import cKDTree
import mh,ras,anim
import fast_simplification as fs
D=mh.D;SK=json.load(open(D+'rigs/default.mhskel'));WW=json.load(open(D+'rigs/default_weights.mhw'))['weights']
KEM=['Hips','Spine','Spine1','Spine2','Neck','Head','LArm0','LArm','LFore','LHand','RArm0','RArm','RFore','RHand','LUp','LLeg','LFoot','RUp','RLeg','RFoot'];KI={k:i for i,k in enumerate(KEM)}
UST=[-1,0,1,2,3,4,3,6,7,8,3,10,11,12,0,14,15,0,17,18]
MIX=['Hips','Spine','Spine1','Spine2','Neck','Head','LeftShoulder','LeftArm','LeftForeArm','LeftHand','RightShoulder','RightArm','RightForeArm','RightHand','LeftUpLeg','LeftLeg','LeftFoot','RightUpLeg','RightLeg','RightFoot']
BAS=['root','spine04','spine03','spine01','neck01','head','clavicle.L','upperarm01.L','lowerarm01.L','wrist.L','clavicle.R','upperarm01.R','lowerarm01.R','wrist.R','upperleg01.L','lowerleg01.L','foot.L','upperleg01.R','lowerleg01.R','foot.R']
def kem(b):
    while b:
        s=b[-1] if b[-2:] in('.L','.R') else ''
        for o,k in(('spine05','Hips'),('spine04','Spine'),('spine03','Spine1'),('spine02','Spine2'),('spine01','Spine2'),('breast','Spine2'),('neck','Neck'),('head','Head'),('pelvis','Hips'),('root','Hips')):
            if b.startswith(o):return KI[k]
        for o,k in(('clavicle','Arm0'),('shoulder01','Arm0'),('upperarm','Arm'),('lowerarm','Fore'),('wrist','Hand'),('upperleg','Up'),('lowerleg','Leg'),('foot','Foot')):
            if b.startswith(o):return KI[s+k]
        b=SK['bones'][b]['parent']
V0,VT,F,FT,G=mh.load();NV=len(V0);W=np.zeros((NV,20))
for b,l in WW.items():
    k=kem(b)
    for i,w in l:W[int(i),k]+=w
W/=W.sum(1,keepdims=True)
tri=lambda f:np.vstack([f[:,[0,1,2]],f[:,[0,2,3]]])
def govde(kadin,yas):
    V=V0.copy();c='female' if kadin else 'male'
    for a,w in(('young',1-yas),('old',yas)):
        mh.target(V,f'macrodetails/universal-{c}-{a}-averagemuscle-averageweight',w);mh.target(V,f'macrodetails/caucasian-{c}-{a}',w)
    return V
def yumusak(V,T,n=1,k=.5):
    a=np.vstack([T[:,[0,1]],T[:,[1,2]],T[:,[2,0]]]);a=np.vstack([a,a[:,::-1]]);
    for _ in range(n):
        s=np.zeros_like(V);c=np.zeros(len(V));np.add.at(s,a[:,0],V[a[:,1]]);np.add.at(c,a[:,0],1);m=c>0;V=V.copy();V[m]=V[m]*(1-k)+k*s[m]/c[m][:,None]
    return V
hexc=lambda h:np.array([(h>>16)&255,(h>>8)&255,h&255])/255.
class Model:
    def __init__(s):s.P=[];s.T=[];s.C=[];s.R=[];s.W=[];s.n=0
    def ekle(s,P,T,C,reg,Wt,hedef=None):
        """hedef: üçgen sayısı"""
        u=np.unique(T);m=-np.ones(len(P),int);m[u]=np.arange(len(u));P,T,Wt=P[u],m[T],Wt[u];C=np.broadcast_to(C,(len(m),3))[u]
        if hedef and hedef<len(T):
            p,t=fs.simplify(P.astype(np.float32),T.astype(np.int32),target_count=hedef,agg=3);j=cKDTree(P).query(p)[1];P,T,Wt,C=p.astype(float),t,Wt[j],C[j]
        s.P.append(P);s.T.append(T+s.n);s.C.append(C);s.R.append(np.full(len(P),reg));s.W.append(Wt);s.n+=len(P)
    def bitir(s):
        s.P,s.T,s.C,s.R,s.W=np.vstack(s.P),np.vstack(s.T),np.vstack(s.C).copy(),np.concatenate(s.R),np.vstack(s.W);s.N=ras.normals(s.P,s.T);return s
def donel(prof,m,mer,ez=1,on=0):
    """dönel yüzey: prof=(yarıçap,y); ez: ön-arka oranı"""
    a=np.linspace(0,2*np.pi,m,endpoint=False);P=np.array([[mer[0]+r*np.sin(t),mer[1]+y+on*r*np.cos(t),mer[2]+r*ez*np.cos(t)] for r,y in prof for t in a]);T=[]
    for i in range(len(prof)-1):
        for j in range(m):
            p,q,r,t=i*m+j,i*m+(j+1)%m,(i+1)*m+j,(i+1)*m+(j+1)%m;T+=[[p,q,r],[q,t,r]]
    return P,np.array(T)
tekk=lambda n,k:np.eye(20)[np.full(n,KI[k])]
def kur(ulke,kadin,yas):
    V=govde(kadin,yas);ayak=V[F[G=='body']].reshape(-1,3)[:,1].min();M=Model()
    B=tri(F[G=='body']);Nb=ras.normals(V,B);TT=tri(F[G=='helper-tights']);TS=tri(F[G=='helper-skirt'])
    J=lambda b,u='head':V[SK['joints'][SK['bones'][b][u]]].mean(0)
    boyun=J('neck01');bas=J('head');bel=J('spine04')[1];kalca=J('upperleg01.L');diz=J('lowerleg01.L')[1];bilek=J('foot.L')[1];el=J('wrist.L');tepe=V[B].reshape(-1,3)[:,1].max()
    ten=hexc(0xd9a184 if not yas>.6 else 0xcf9a80);sac=hexc([0x6a452a,0x8a5a2e][kadin]) if ulke==0 else hexc([0x4a3a30,0xb48a52][kadin])
    if yas>.6:sac=hexc(0xa8a29a)
    # --- baş ve boyun ---
    kafa=(W[:,KI['Head']]>.5)|((W[:,KI['Neck']]>.2)&(V[:,1]>boyun[1]-.35));f=B[kafa[B].all(1)];C=np.tile(ten,(NV,1));z=V[:,2];y=V[:,1];x=np.abs(V[:,0])
    goz=V[F[G=='helper-l-eye']].reshape(-1,3).mean(0);ey=goz[1]
    k=np.exp(-((x-goz[0])**2+((y-ey-.0)*1.5)**2)/.035);C*=1-.22*k[:,None]*(z>.8)[:,None]                    # göz çukuru gölgesi
    kas=np.exp(-((y-ey-.19)/.06)**2-((x-.34)/.24)**4)*(z>.8)*.6;C=C*(1-kas[:,None])+kas[:,None]*sac*.55
    ag=J('special04')if 'special04' in SK['bones'] else None
    lt=np.unique(np.concatenate([[int(i) for i,w in WW[b] if w>.35] for b in WW if b.startswith('oris')]))
    dudak=lt[(np.abs(Nb[lt][:,2])>.2)];ym=np.median(V[dudak][:,1]);dd=np.exp(-((x/.3)**2+((y-ym)/.105)**2)**2)*(z>1);C=C*(1-dd[:,None]*.75)+dd[:,None]*.75*hexc(0xb0584e if kadin else 0xa8685a)
    yan=np.exp(-(((x-.55)/.25)**2+((y-ey+.55)/.3)**2))*(z>.6);C=C*(1-.35*yan[:,None])+.35*yan[:,None]*hexc(0xd8785f)          # yanak
    C*=(.8+.2*np.clip((y-boyun[1]-.1)/.9,0,1))[:,None]
    P=V.copy()
    # saç: alın çizgisinin gerisi
    alin=ey+(.66 if kadin else .8);sm=lambda a,b,v:np.clip((v-a)/(b-a),0,1);sinir=np.where(z>.55,alin,np.interp(z,[-.9,-.2,.25,.55],[ey-.75 if not kadin else ey-1.05,ey-.45,ey+.05,alin]));sm_=sm(-.02,.1,y-sinir)*kafa
    kulak=(x>.72)&(np.abs(y-ey+.1)<.42)&(z<.62)&(z>-.12);sm_[kulak&(x>.8)]=0
    P+=Nb*(sm_*(.13 if kadin else .09))[:,None];C=C*(1-sm_[:,None])+sm_[:,None]*sac*(.82+.3*np.sin(V[:,[0]]*21+V[:,[2]]*7)**2*.6)
    if not kadin and (yas>.6 or ulke==1): # sakal
        s=sm(.0,.12,(ym+.06-np.abs(x)*.0)-y+np.clip(x-.3,0,1)*1.1)*(z>.3)*(y>ym-.95)*(1-dd)*sm(boyun[1]+.35,boyun[1]+.55,y)*(np.minimum(1,Nb[:,1]+1.5));s=np.clip(s,0,1);P+=Nb*(s*.12)[:,None];C=C*(1-s[:,None])+s[:,None]*sac*.9
    M.ekle(P,f,C,0,W,1500)
    for s in 'lr': # gözler
        t=tri(F[G==f'helper-{s}-eye']);u=np.unique(t);c=V[u].mean(0);d=np.hypot(V[:,0]-c[0],V[:,1]-c[1]);E=np.where((d<.035)[:,None],.03,np.where((d<.08)[:,None],hexc(0x4a6a84 if ulke else 0x5a3f28),np.array([.9,.88,.85])));M.ekle(V+[0,0,.012],t,E,0,W)
    # --- eller ---
    f=B[(np.maximum(W[:,KI['LHand']],W[:,KI['RHand']])[B]>.35).all(1)];eldiven=ulke==1;M.ekle(V+Nb*(.05 if eldiven else 0),f,hexc(0x4a3524) if eldiven else ten*.96,0,W,420)
    # --- pantolon / çorap ---
    Nt=ras.normals(V,TT);gd=W[:,[KI[k] for k in KEM if k[1:] in('Up','Leg','Foot')]].sum(1);ortak=lambda q:np.repeat(q[:,None],3,1)
    if not kadin or 1:
        f=TT[((V[TT][:,:,1]<(bel+.15 if not kadin else (diz-1.6 if ulke==0 else diz-.7)+.9))&(V[TT][:,:,1]>bilek-.05)).all(1)&((W[TT][:,:,[KI['LHand'],KI['RHand'],KI['LFore'],KI['RFore'],KI['LArm'],KI['RArm']]].sum(2)<.3).all(1))]
        kn=np.interp(V[:,1],[bilek,diz,kalca[1]],[.2,.14,.08]) if not kadin else .05;P=V+Nt*np.reshape(kn,(-1,1));kir=.9+.1*np.sin(V[:,1]*9+V[:,0]*4+V[:,2]*6)*np.exp(-((V[:,1]-diz)/1.1)**2)-.18*np.exp(-((V[:,1]-bilek)/.5)**2);M.ekle(P,f,ortak(kir),2,W,700 if not kadin else 300)
    # --- çizme ---
    yk=bilek+(1.5 if ulke or kadin else .45);f=B[(V[B][:,:,1]<yk).all(1)&(gd[B]>.5).all(1)];P=V+Nb*np.where(V[:,1]<ayak+.35,.16,.26 if yk>bilek+1 else .17)[:,None];P[:,1]=np.maximum(P[:,1],ayak-.1)
    ust=np.unique(f);C=np.tile(hexc(0x3f2a1c if ulke==0 else 0x5a4a3c),(NV,1))*(.8+.4*sm(ayak,ayak+1,V[:,1]))[:,None]
    if ulke:C[V[:,1]>yk-.55]=hexc(0xb9ad9c)
    C[V[:,1]<ayak+.12]=hexc(0x1c1612);M.ekle(P,f,C,0,W,520)
    # --- üst giysi ---
    etek=(kalca[1]-1.9 if not kadin else (diz-1.6 if ulke==0 else diz-.7)) if ulke or kadin else kalca[1]-.45
    kol=W[:,[KI[k] for k in('LHand','RHand')]].sum(1);f=TT[((V[TT][:,:,1]>bel-.6)|(W[TT][:,:,[6,7,8,10,11,12]].sum(2)>.5)).all(1)&(kol[TT]<.6).all(1)]
    f=f[(gd[f]<.5).all(1)];ka=.30 if ulke else (.13 if kadin else .19);onk=W[:,[KI['LFore'],KI['RFore']]].sum(1);P=V+Nt*(ka+.05*np.sin(onk*3)*0)[None][0] if 0 else V+Nt*ka
    kir=1-.13*np.abs(np.sin(V[:,1]*5.5+V[:,2]*3+np.abs(V[:,0])*2.5))*np.clip(onk*2+.35,0,1)
    C=ortak(kir);rg=1
    if ulke==0 and not kadin: # yelek: gövde A rengi, kollar gömlek
        kl=(W[:,[6,7,8,9,10,11,12,13]].sum(1)>.55);ff=f[kl[f].any(1)];M.ekle(V+Nt*.14,ff,ortak(kir)*hexc(0xe6dcc6),0,W,560);f=f[~kl[f].all(1)]
    M.ekle(P,f,C,1,W,900 if not(ulke==0 and not kadin) else 460)
    # etek / palto eteği
    Ns=ras.normals(V,TS);
    if (Ns[TS].reshape(-1,3)*(V[TS].reshape(-1,3)-[0,0,V[TS][:,:,2].mean()])*[1,0,1]).sum()<0:Ns=-Ns;TS=TS[:,::-1]
    f=TS[(V[TS][:,:,1]>etek).all(1)];ac=np.clip((bel-V[:,1])/6,0,1);pl=np.arctan2(V[:,0],V[:,2]);P=V+Ns*(ka+.06+ac*(.5 if kadin else .25)*(1+.35*np.sin(pl*9)*kadin))[:,None];Ws=W.copy()
    # etek iki bacağı ortalayarak izler
    t=np.clip((kalca[1]+.3-V[:,1])/2.2,0,1);sol=np.clip(.5+V[:,0]/1.7,0,1);sol=sol*sol*(3-2*sol);Ws[:]=0;d=np.clip((kalca[1]-V[:,1])/7,0,1)*.0;Ws[:,0]=1-t*.9;Ws[:,KI['LUp']]=t*.9*sol;Ws[:,KI['RUp']]=t*.9*(1-sol)
    C=ortak((.93+.12*np.cos(pl*9)*ac*kadin)*(1-.12*ac));alt=V[:,1]<np.sort(np.unique(V[f][:,:,1]))[0]+.45
    if ulke:C[alt]=np.array([1.6,1.55,1.45])
    M.ekle(P,f,C,1,Ws,520);  # iç yüz
    M.ekle(P-Ns*.04,f[:,::-1],ortak(np.full(NV,.35)),1,Ws,240)
    # --- aksesuar ---
    m0=np.array([0,bel-.1,V[TS][:,:,2].mean()]);bx=np.abs(P[np.abs(V[:,1]-bel)<.5][:,0]).max() if 0 else None
    def halka(y0,h,kal,renk,reg=0): # gövdeyi saran bant
        u=np.unique(np.concatenate([np.unique(TT),np.unique(TS)]));u=u[(np.abs(V[u][:,1]-y0)<.45)&(W[u][:,[6,7,8,9,10,11,12,13]].sum(1)<.3)];c=V[u].mean(0);a=np.arctan2(V[u][:,0]-c[0],V[u][:,2]-c[2]);r=np.hypot(V[u][:,0]-c[0],V[u][:,2]-c[2]);A=np.linspace(-np.pi,np.pi,20,endpoint=False);Rr=np.array([r[np.abs(np.angle(np.exp(1j*(a-t))))<.35].max() for t in A])+kal
        P=[];T=[]
        for q,(yy,e) in enumerate(((-h,-.05),(-h,0),(h,0),(h,-.05))):P+=[[c[0]+(R_+e)*np.sin(t),y0+yy,c[2]+(R_+e)*np.cos(t)] for t,R_ in zip(A,Rr)]
        for q in range(3):
            for j in range(20):p0,p1,p2,p3=q*20+j,q*20+(j+1)%20,(q+1)*20+j,(q+1)*20+(j+1)%20;T+=[[p0,p1,p2],[p1,p3,p2]]
        P=np.array(P);w=W[u][cKDTree(V[u]).query(P)[1]];M.ekle(P,np.array(T),renk,reg,w)
    halka(bel-.05,.13,ka+.12,hexc(0x3a2718))
    if kadin and ulke==0: # önlük
        A=np.linspace(-.62,.62,7);ys=np.linspace(bel,etek+.7,7);src=np.unique(TS);tr=cKDTree(P[src]);Q=[]
        for yy in ys:
            for a in A:
                j=src[np.argsort(np.hypot((P[src][:,0]-a*1.15*(1+(bel-yy)*.08))*1,(P[src][:,1]-yy)*2)+(P[src][:,2]<.2)*9)[0]];Q.append([a*1.15*(1+(bel-yy)*.08),yy,P[j][2]+.09])
        Q=np.array(Q);T=[]
        for i in range(6):
            for j in range(6):p=i*7+j;T+=[[p,p+7,p+1],[p+1,p+7,p+8]]
        M.ekle(Q,np.array(T),hexc(0xeee6d4),0,Ws[src][tr.query(Q)[1]])
    if ulke: # atkı / kürk yaka
        Pp,T=donel([(.62,-.05),(.86,.0),(.98,.2),(.92,.44),(.74,.5)],18,boyun+[0,-.02,.12],1.0,on=-.12);M.ekle(Pp,T,hexc(0xb9ad9c) if not kadin else np.array([.95]*3),0 if not kadin else 2,.6*tekk(len(Pp),'Spine2')+.4*tekk(len(Pp),'Neck'))
    else:
        Pp,T=donel([(.60,-.12),(.70,.0),(.66,.26),(.6,.28)],16,boyun+[0,.05,.1],1.0,on=-.1);M.ekle(Pp,T,hexc(0xe6dcc6) if not kadin else hexc(0xeee6d4),0,.5*tekk(len(Pp),'Spine2')+.5*tekk(len(Pp),'Neck'))
    hc=np.array([0,0,V[f_:=np.unique(B[kafa[B].all(1)])][V[f_][:,1]>ey][:,2].mean()]);
    if ulke==0 and not kadin: # fötr şapka
        y0=ey+.72;Pp,T=donel([(.9,-.03),(1.62,-.0),(1.66,.05),(1.0,.1),(.97,.26),(.93,.62),(.78,.95),(.45,1.02),(.02,.95)],20,[0,y0,hc[2]-.02],1.12,on=-.05);C=np.tile(hexc(0x5a4330),(len(Pp),1));C[60:100]=hexc(0x2a1c14);M.ekle(Pp,T,C,0,tekk(len(Pp),'Head'))
    if ulke==1: # kürklü kalpak
        y0=ey+.42;pr=[(.86,-.05),(1.06,.05),(1.1,.3),(1.04,.52),(.98,.56),(.97,.8),(.8,1.12),(.4,1.28),(.02,1.3)];Pp,T=donel(pr,20,[0,y0,hc[2]],1.13,on=.0);C=np.tile(hexc(0x6a5240 if not kadin else 0x9a8a78),(len(Pp),1));C*=(.85+.3*np.random.default_rng(3).random(len(Pp)))[:,None];rgk=np.arange(len(Pp))>=80
        if not kadin:C[80:]=hexc(0x3a332e)
        M.ekle(Pp,T,C,0,tekk(len(Pp),'Head'))
        if not kadin:
            for s in(-1,1):Pp,T=donel([(.02,-1.05),(.2,-.98),(.3,-.6),(.32,-.1),(.2,.1)],10,[s*.92,y0+.1,hc[2]+.12],1.3);Pp[:,0]=s*.92+(Pp[:,0]-s*.92)*.45;M.ekle(Pp,T,hexc(0x6a5240)*.95,0,tekk(len(Pp),'Head'))
        else:
            Pp,T=donel([(.02,-1.9),(.2,-1.75),(.27,-1.2),(.3,-.5),(.24,0)],9,[0,ey-.1,V[f_][:,2].min()+.02],.9);M.ekle(Pp,T,sac*.95,0,.6*tekk(len(Pp),'Head')+.4*tekk(len(Pp),'Neck'))
    if kadin and ulke==0:
        Pp,T=donel([(.02,-.42),(.3,-.3),(.44,0),(.3,.3),(.02,.42)],12,[0,ey+.45,V[f_][:,2].min()-.18],.9);M.ekle(Pp,T,sac*.92,0,tekk(len(Pp),'Head'))
    M.bitir();M.ayak=ayak-.1;M.B=np.array([J(b) for b in BAS]);M.boy=tepe-M.ayak
    # üçgen yönü denetimi: her parça dışarı baksın
    return M
# --- pozlar ---
YON={'LArm':('LFore','LeftForeArm'),'LFore':('LHand','LeftHand'),'RArm':('RFore','RightForeArm'),'RFore':('RHand','RightHand'),'LUp':('LLeg','LeftLeg'),'LLeg':('LFoot','LeftFoot'),'RUp':('RLeg','RightLeg'),'RLeg':('RFoot','RightFoot')}
def poz(M,R,kalcaY=None,ref=None):
    """R: kemik→dünya dönüşü (dinlenme duruşuna göre). kemik matrisleri 20×3×4"""
    P=np.zeros((20,3));O=np.zeros((20,3,4))
    for i,k in enumerate(KEM):
        if i==0:P[0]=M.B[0]
        else:P[i]=P[UST[i]]+R[KEM[UST[i]]].apply(M.B[i]-M.B[UST[i]])
        m=R[k].as_matrix();O[i,:,:3]=m;O[i,:,3]=P[i]-m@M.B[i]
    return O
def uygula(M,O):
    return np.einsum('vk,kij,vj->vi',M.W,O,np.hstack([M.P,np.ones((len(M.P),1))]))
def oturt(M,O,dy=None):
    y=uygula(M,O)[:,1].min();O[:,1,3]+=(M.ayak-y if dy is None else dy);return O
def aktar(M,ad_,t):
    R,P=anim.dunya(ad_,t);o={}
    for k,m in zip(KEM,MIX):
        r=R[m]*anim.RT[m].inv()
        if k in YON or k in('LHand','RHand'):
            kk=k if k in YON else k[0]+'Fore';c,mc=YON[kk];a=M.B[KI[c]]-M.B[KI[kk]];mk=MIX[KI[kk]];b=anim.PT[mc]-anim.PT[mk];al,_=Ro.align_vectors([b/np.linalg.norm(b)],[a/np.linalg.norm(a)]);r=r*al
        o[k]=r
    return o
E=lambda x=0,y=0,z=0:Ro.from_euler('xyz',[x,y,z],degrees=True)
def kolindir(M,R,s,ileri=0,yana=8,dirsek=15,ic=0):
    """serbest kol: aşağı sarkar. s=+1 sol(+x)"""
    k='L' if s>0 else 'R';g=R['Spine2'];a=M.B[KI[k+'Fore']]-M.B[KI[k+'Arm']];b=M.B[KI[k+'Hand']]-M.B[KI[k+'Fore']]
    def yon(i,y):i,y=np.radians(i),np.radians(y);return np.array([np.sin(y)*s,-np.cos(i)*np.cos(y),np.sin(i)*np.cos(y)])
    for kk,v,d in((k+'Arm',a,yon(ileri,yana)),(k+'Fore',b,yon(ileri+dirsek,yana-ic))):
        r,_=Ro.align_vectors([d],[v/np.linalg.norm(v)]);R[kk]=g*r
    R[k+'Hand']=R[k+'Fore']
KARE={}
def pozlar(M,kadin):
    L=[];ad_=[]
    def koy(n,l):KARE[n]=(len(L),len(l));L.extend(l)
    dur=anim.sure('Walk');Y=[]
    for i in range(24):
        R=aktar(M,'Walk',dur*i/24);
        for k in('Hips','Spine','Spine1','Spine2','Neck','Head'):R[k]=Ro.from_rotvec(R[k].as_rotvec()*.55)
        f=np.sin(2*np.pi*i/24);O=poz(M,R);Y.append(oturt(M,O))
    koy('yuru',Y);dur=anim.sure('Run');Y=[]
    for i in range(20):R=aktar(M,'Run',dur*i/20);Y.append(poz(M,R))
    alt=[uygula(M,O)[:,1].min() for O in Y]
    for O in Y:O[:,1,3]+=M.ayak-min(alt)+0
    koy('kos',Y)
    ayakta=lambda e=0,bas=(0,0),dn=0:{**{k:E() for k in KEM},'Spine':E(e*.5,dn*.3),'Spine1':E(e*.8,dn*.6),'Spine2':E(e,dn),'LArm0':E(e,dn),'RArm0':E(e,dn),'Neck':E(e+bas[0]*.5,dn+bas[1]*.5),'Head':E(e+bas[0],dn+bas[1])}
    def bacak(R,a=4):
        for s,k in((1,'L'),(-1,'R')):
            for q in('Up','Leg'):
                v=M.B[KI[YON[k+q][0]]]-M.B[KI[k+q]];d=np.array([s*np.sin(np.radians(a)),-1,.0]);r,_=Ro.align_vectors([d/np.linalg.norm(d)],[v/np.linalg.norm(v)]);R[k+q]=r
    Y=[]
    for i in range(16):
        t=2*np.pi*i/16;R=ayakta(1.2*np.sin(t),(2,9*np.sin(t)),2*np.sin(t));bacak(R)
        for s in(1,-1):kolindir(M,R,s,3+1.5*np.sin(t),9,14)
        Y.append(oturt(M,poz(M,R)))
    koy('dur',Y);Y=[]
    for i in range(24): # konuşma: el hareketleri
        t=2*np.pi*i/24;R=ayakta(2,(4*np.sin(2*t),5*np.sin(t)),4*np.sin(t));bacak(R,5);kolindir(M,R,1,22+9*np.sin(t),12,70+18*np.sin(2*t),ic=18);kolindir(M,R,-1,12+16*np.clip(np.sin(t+2),0,1),12,30+55*np.clip(np.sin(t+2),0,1),ic=10);Y.append(oturt(M,poz(M,R)))
    koy('konus',Y);Y=[]
    for i in range(8): # oturma
        t=2*np.pi*i/8;R=ayakta(3+1.5*np.sin(t),(5,8*np.sin(t)));
        for s,k in((1,'L'),(-1,'R')):
            for q,d in(('Up',[s*.12,-.1,1]),('Leg',[0,-1,.08])):
                v=M.B[KI[YON[k+q][0]]]-M.B[KI[k+q]];d=np.array(d);r,_=Ro.align_vectors([d/np.linalg.norm(d)],[v/np.linalg.norm(v)]);R[k+q]=r
            kolindir(M,R,s,30,8,52,ic=8)
        O=poz(M,R);y=M.B[KI['LLeg']][1]-(M.B[KI['LFoot']][1])
        ay=min(uygula(M,O)[M.W[:,[16,19]].sum(1)>.5][:,1]);O[:,1,3]+=M.ayak-ay;Y.append(O)
    koy('otur',Y);Y=[]
    for i in range(8): # korkudan çömelme
        t=2*np.pi*i/8;R=ayakta(38+2*np.sin(3*t),(12,0))
        for s,k in((1,'L'),(-1,'R')):
            for q,d in(('Up',[s*.3,-.25,1]),('Leg',[0,-1,-.75])):
                v=M.B[KI[YON[k+q][0]]]-M.B[KI[k+q]];d=np.array(d);r,_=Ro.align_vectors([d/np.linalg.norm(d)],[v/np.linalg.norm(v)]);R[k+q]=r
            kolindir(M,R,s,95,14,72,ic=20)
        Y.append(oturt(M,poz(M,R)))
    koy('sin',Y);return np.array(L)
def goster(M,O,yaw,S=420,A=(0xb0703a,0x4a4038)):
    P=uygula(M,O);N=ras.normals(P,M.T);r=Ro.from_euler('y',yaw,degrees=True);P=r.apply(P-[0,M.ayak,0]);N=r.apply(N);k=(S-20)/18.5;Q=np.stack([S*.36+P[:,0]*k,S-10-P[:,1]*k,P[:,2]],1);H=S;W_=int(S*.72);tid,bc,_=ras.raster(Q,M.T,W_,H)
    c=M.C.copy();c[M.R==1]*=hexc(A[0]);c[M.R==2]*=hexc(A[1]);l=.45+.6*np.clip(N@np.array([.4,.6,.7]),0,1);c=c*l[:,None];im=np.full((H,W_,3),.78);m=tid>=0;im[m]=np.einsum('pk,pkc->pc',bc[m],c[M.T[tid[m]]]);return (np.clip(im,0,1)*255).astype(np.uint8)[:,:,::-1]
TIP=[(0,0,.2),(0,1,.1),(1,0,.35),(1,1,.15)];RNK=[(0x7a5a34,0x4a4038),(0x9a4a34,0x5a4a3a),(0x46586e,0x37322e),(0x6e3a44,0x8a3030)]
if __name__=='__main__':
    MS=[kur(*t) for t in TIP];PZ=[pozlar(M,t[1]) for M,t in zip(MS,TIP)];print(KARE,[(len(M.P),len(M.T)) for M in MS])
    sat=[]
    for M,p,a in zip(MS,PZ,RNK):
        k=lambda n,i=0:p[KARE[n][0]+i];sat.append(np.hstack([goster(M,O,y,A=a) for O,y in((k('dur'),0),(k('dur'),60),(k('dur'),180),(k('yuru',6),70),(k('kos',5),70),(k('konus',4),25),(k('otur'),60),(k('sin'),50))]))
    cv2.imwrite('b.png',np.vstack(sat));cv2.imwrite('y.png',np.hstack([goster(M,p[KARE['dur'][0]],y,S=1500,A=a)[20:420,330:750] for M,p,a in zip(MS,PZ,RNK) for y in(15,)]+[goster(MS[1],PZ[1][KARE['dur'][0]],110,S=1500,A=RNK[1])[80:480,330:750]]))
    # --- dosya: başlık + köşeler + uzak dizin + kemik kareleri ---
    parca=[];bas=[]
    def yaz(a):
        b=a.tobytes();b+=b'\0'*(-len(b)%4);parca.append(b)
    for M,p in zip(MS,PZ):
        olcek=2.66/18.5;P=(M.P-[0,M.ayak,0])*olcek;lo=P.min(0);sc=(P.max(0)-lo).max()/65535;w=M.W;ix=np.argsort(-w,1)[:,:4];ww=np.take_along_axis(w,ix,1);ww/=ww.sum(1,keepdims=True);wb=np.round(ww*255).astype(int);wb[:,0]+=255-wb.sum(1)
        O=p.copy();O[:,:,:,3]=(O[:,:,:,3]+O[:,:,:,:3]@np.array([0,M.ayak,0])-[0,M.ayak,0])*olcek
        np.savetxt('g.txt',P.ravel(),fmt='%.5f');np.savetxt('t.txt',M.T.ravel(),fmt='%d');open('n.txt','w').write('\n'.join('%.4f'%q for q in np.hstack([M.C*.5,M.R[:,None]*3.]).ravel()))
        al=lambda t:np.array(json.loads(subprocess.check_output(['node','sade.mjs',str(t)])));near,far=al(5200),al(850)
        u=np.unique(np.concatenate([near,far]));mm=np.zeros(len(P),int);mm[u]=np.arange(len(u));near,far=mm[near].astype(np.uint16),mm[far].astype(np.uint16);P,ix,wb,NN,CC,RR=P[u],ix[u],wb[u],M.N[u],M.C[u],M.R[u];O=O.astype(np.float16)
        bas.append(dict(v=len(P),i=len(near),f=len(far),lo=lo.tolist(),s=sc,kare=len(O)))
        yaz(np.round((P-lo)/sc).astype(np.uint16));yaz(np.hstack([np.round(NN*127),RR[:,None]]).astype(np.int8));yaz(np.hstack([np.clip(np.round(CC*127),0,255),0*RR[:,None]]).astype(np.uint8));yaz(ix.astype(np.uint8));yaz(wb.astype(np.uint8));yaz(near);yaz(far);yaz(np.round(np.where(np.arange(4)==3,O.astype(float)*8000,O.astype(float)*30000)).astype(np.int16))
    h=json.dumps(dict(m=bas,kare=KARE,kemik=20)).encode();h+=b' '*(-len(h)%4);open('halk.bin','wb').write(struct.pack('<I',len(h))+h+b''.join(parca));print('halk.bin',sum(map(len,parca)),[b['f']//3 for b in bas])
    import pickle;pickle.dump((MS,PZ,KARE),open('m.pkl','wb'))
