# Urfa City oyuncu karakterleri: MakeHuman (CC0) gövdesinden tam ayrıntılı dört kişi → kisi.bin
# 0 günlük giysili erkek · 1 puşili, şalvarlı erkek · 2 günlük giysili kadın · 3 fistanlı, kadife yelekli, alınlıklı kadın
# İskelet ve hareketler kalabalıkla aynıdır (halk.bin, poz 0 erkek, poz 1 kadın).
import sys,json,struct,numpy as np,cv2
sys.path[:0]=['/home/claude/ucan-ada/araclar/halk','/home/claude/ucan-ada/araclar']
import os;os.chdir('/home/claude/halk')
from yap import *
sm=lambda a,b,v:(lambda t:t*t*(3-2*t))(np.clip((v-a)/(b-a),0,1))
TB,TT,TS,TH=[tri(F[G==g]) for g in('body','helper-tights','helper-skirt','helper-hair')]
KOL=[KI[k] for k in('LArm','LFore','LHand','RArm','RFore','RHand')]
def dis(P,T): # üçgenler dışarı baksın
    N=ras.normals(P,T);u=np.unique(T);return T if (N[u]*(P[u]-P[u].mean(0))*[1,.2,1]).sum()>0 else T[:,::-1]
def kabuk(M,sat,ren,Wt,n=44,dal=None):
    """yatay halkalar: (y,rx,rz,cz,ön açıklık°,arka sarkma[,renk çarpanı])"""
    P=[];C=[];T=[];m=n+1
    for i,r in enumerate(sat):
        y,rx,rz,cz,ac,sark=r[:6];a0=np.radians(ac);a=np.linspace(a0,2*np.pi-a0,m);k=(1-np.cos(a))/2;d=1+(dal(i,a) if dal else 0);P.append(np.stack([np.sin(a)*rx*d,y-sark*k**2,cz+np.cos(a)*rz*d],1));c=np.asarray(r[6] if len(r)>6 and np.ndim(r[6]) else np.asarray(ren)*(r[6] if len(r)>6 else 1));C.append(np.broadcast_to(c,(m,3)))
    for j in range(len(sat)-1):
        for i in range(n):q=j*m+i;T+=[(q,q+m,q+1),(q+1,q+m,q+m+1)]
    P=np.concatenate(P);T=dis(P,np.array(T));M.ekle(P,T,np.concatenate(C),0,Wt(P));return P,T
def agr(P,*l):
    w=np.zeros((len(P),20))
    for k,v in l:w[:,KI[k]]+=v
    return w/w.sum(1,keepdims=True)
def ayakkabi(M,V,ayak,bilek,ust,ren,taban,yk=.55):
    f=TT[(V[TT][:,:,1]<bilek+yk).all(1)&(W[TT][:,:,[KI['LFoot'],KI['RFoot'],KI['LLeg'],KI['RLeg']]].sum(2)>.6).all(1)]
    if len(f)<50:raise SystemExit('ayak yok')
    P=yumusak(V,f,7,.5);N=ras.normals(P,f);y=V[:,1];P=P+N*np.where(y<ayak+.9,.17,.13)[:,None];P[:,1]=np.maximum(P[:,1],ayak-.1)
    on=V[:,2]>V[f][:,:,2].min()+1.6;C=np.tile(hexc(ren),(NV,1))*(.86+.2*sm(ayak,ayak+1,y))[:,None];C[P[:,1]<ayak+.13]=hexc(taban);M.ekle(P,f,C,0,W)
def bas_(M,V,kadin,ten,sac,sakal,orten=False):
    J=lambda b,u='head':V[SK['joints'][SK['bones'][b][u]]].mean(0)
    boyun=J('neck01');Nb=ras.normals(V,TB);x=np.abs(V[:,0]);y=V[:,1];z=V[:,2]
    kafa=(W[:,KI['Head']]>.3)|((W[:,[KI['Neck'],KI['Spine2']]].sum(1)>.3)&(y>boyun[1]-.75)&(x<1.15));f=TB[kafa[TB].all(1)]
    gz=V[np.unique(F[G=='helper-l-eye'])].mean(0);gx,ey=abs(gz[0]),gz[1]
    C=np.tile(ten,(NV,1))
    k=np.exp(-((x-gx)/.24)**2-((y-ey-.03)/.15)**2)*(z>1.);C*=1-.2*k[:,None]
    kir=np.exp(-((x-gx)/.2)**4-((y-ey-.075)/.032)**2)*(z>1.2)*.75;C=C*(1-kir[:,None])+kir[:,None]*hexc(0x2a1c16)          # üst kirpik çizgisi
    kas=np.exp(-((y-ey-.235-.05*np.cos((x-gx)*6))/(.05 if not kadin else .035))**2-((x-gx-.02)/.21)**4)*(z>1.05)*(.85 if not kadin else .7);C=C*(1-kas[:,None])+kas[:,None]*sac*.8
    lt=np.unique(np.concatenate([[int(i) for i,w in WW[b] if w>.35] for b in WW if b.startswith('oris')]));dud=lt[np.abs(Nb[lt][:,2])>.2];ym=np.median(V[dud][:,1])
    dd=np.exp(-(((x/.3)**2+((y-ym)/.1)**2)**2))*(z>1.25)*(.7 if kadin else .5);C=C*(1-dd[:,None])+dd[:,None]*hexc(0xb2524c if kadin else 0xa0645a)
    yn=np.exp(-(((x-.55)/.25)**2+((y-ey+.5)/.28)**2))*(z>.6)*(.22 if kadin else .12);C=C*(1-yn[:,None])+yn[:,None]*hexc(0xd07060)
    C*=(.84+.16*np.clip((y-boyun[1]-.1)/.9,0,1))[:,None]
    P=V.copy()
    if sakal: # kısa sakal ve bıyık: yalnız renk ve çok ince kabarıklık
        s=sm(-.02,.16,(ym-.02-y)+np.clip(x-.28,0,1)*1.05)*(z>.25)*sm(boyun[1]+.3,boyun[1]+.65,y)*(x<.9);b=np.exp(-((y-ym-.155)/.055)**2-(x/.3)**6)*(z>1.3)*.9;s=np.clip(np.maximum(s*(1-dd*1.6),b),0,1)*sakal;P+=Nb*(s*.035)[:,None];C=C*(1-s[:,None]*.86)+s[:,None]*.86*sac*(.9+.2*np.sin(V[:,[0]]*60)*np.sin(V[:,[1]]*50))
    if not orten:
        alin=ey+(.64 if not kadin else .62);sin_=np.where(z>.75,alin+.1*np.cos(x*3),np.interp(z,[-.9,-.25,.2,.5,.75],[ey-.62,ey-.35,ey+.02,ey+.3,alin]));sc=sm(-.03,.07,y-sin_)*(W[:,KI['Head']]>.3);kul=(x>.7)&(np.abs(y-ey+.08)<.42)&(z<.6)&(z>-.15);sc[kul&(x>.76)]=0
        hc=(.10+.13*sm(ey+.4,ey+1.1,y)+.06*np.sin(V[:,0]*9+V[:,2]*4)*sm(ey+.5,ey+1,y)) if not kadin else np.full(NV,.1);P+=Nb*(sc*hc)[:,None];tl=.8+.35*np.sin(V[:,0]*26+V[:,2]*9)**2;C=C*(1-sc[:,None])+sc[:,None]*sac*tl[:,None]
    M.ekle(P,f,C,0,W)
    for s in 'lr':
        t=tri(F[G==f'helper-{s}-eye']);u=np.unique(t);c=V[u].mean(0);d=np.hypot(V[:,0]-c[0],V[:,1]-c[1]);E=np.where((d<.03)[:,None],.02,np.where((d<.072)[:,None],hexc(0x4a2f1c),np.array([.74,.71,.68])*(1-.45*sm(.02,.1,V[:,1]-c[1]))[:,None]));M.ekle(V-[0,0,.012],t,E,0,W)
    return boyun,ey
def eller(M,V,ten,pay=.3):
    f=TB[(np.maximum(W[:,KI['LHand']],W[:,KI['RHand']])[TB]>pay).all(1)];M.ekle(V,f,ten*.97,0,W)
def erkek(gel):
    V=govde(0,.2);ayak=V[TB].reshape(-1,3)[:,1].min();J=lambda b,u='head':V[SK['joints'][SK['bones'][b][u]]].mean(0);bel=J('spine04')[1];kalca=J('upperleg01.L')[1];diz=J('lowerleg01.L')[1];bilek=J('foot.L')[1];M=Model();ten=hexc(0xc99272);sac=hexc(0x2a1f1a)
    boyun,ey=bas_(M,V,0,ten,sac,1.,gel);eller(M,V,ten);Nt=ras.normals(V,TT);y=V[:,1];gd=W[:,[KI[k] for k in('LUp','LLeg','LFoot','RUp','RLeg','RFoot')]].sum(1);kw=W[:,KOL].sum(1);onk=W[:,[KI['LFore'],KI['RFore']]].sum(1);el=W[:,[KI['LHand'],KI['RHand']]].sum(1)
    ayakkabi(M,V,ayak,bilek,0,0xe8e6e0 if not gel else 0x2e1f16,0xbdb9b0 if not gel else 0x14100d)
    ink=(y[TT]<bel+.4).all(1)&(y[TT]>bilek-.45).all(1)&((V[TT][:,:,2]<J('foot.L')[2]+.62)|(y[TT]>bilek+.7)).all(1)&(kw[TT]<.3).all(1)
    if not gel:
        kn=np.interp(y,[bilek-.1,bilek+.5,diz,kalca],[.3,.24,.15,.1]);kr=.035*np.sin(y*7+V[:,0]*3)*np.exp(-((y-bilek-.4)/.7)**2)+.02*np.sin(y*9+V[:,2]*5)*np.exp(-((y-diz)/.8)**2);P=V+Nt*(kn+kr)[:,None]
        C=np.tile(hexc(0x33496b),(NV,1))*(1+.16*np.exp(-((y-diz-1.6)/1.6)**2)*(Nt[:,2]>.3)+.06*np.sin(y*9+V[:,2]*5)-.12*np.exp(-((y-bilek)/.4)**2))[:,None];P[:,1]=np.where(gd>.5,np.maximum(P[:,1],bilek+.02),P[:,1]);M.ekle(P,TT[ink],C,0,W)
        # gömlek: kolları dirsek altına kıvrılmış
        f=TT[((y[TT]>kalca-.35)|(kw[TT]>.5)).all(1)&(gd[TT]<.62).all(1)&(onk[TT]<.93).all(1)&(el[TT]<.05).all(1)];ky=V[f].mean(1);f=f[~((W[f][:,:,[KI['LFore'],KI['RFore']]].sum(2)>.6).all(1)&(np.abs(ky[:,0])>np.abs(V[W[:,KI['LFore']]>.6][:,0]).min()+.9))]
        ka=.17+.05*sm(bel+.3,kalca-.2,y)+.03*np.sin(y*6+np.abs(V[:,0])*3)*sm(.2,.8,kw)+.018*np.sin(y*5+V[:,2]*4+V[:,0]*2);P=V+Nt*ka[:,None];C=np.tile(hexc(0x9fb6cc),(NV,1))*(1+.05*np.sin(y*5+V[:,2]*4+V[:,0]*2)-.1*sm(.3,.9,kw)*np.sin(y*6+np.abs(V[:,0])*3)**2)[:,None];M.ekle(P,f,C,0,W);src=np.unique(f)
        # kolun açıkta kalan kısmı
        fk=TB[(W[TB][:,:,[KI['LFore'],KI['RFore'],KI['LHand'],KI['RHand']]].sum(2)>.45).all(1)&(np.maximum(W[:,KI['LHand']],W[:,KI['RHand']])[TB]<.6).any(1)];M.ekle(V,fk,ten*.98,0,W)
        # düğme sırası ve cep
        def onde(x,yy,pay):
            j=src[np.argmin((P[src][:,0]-x)**2+(P[src][:,1]-yy)**2+(P[src][:,2]<.3)*9)];d=np.hypot(P[src][:,0]-x,P[src][:,1]-yy)+(P[src][:,2]<.2)*9;o=np.argsort(d)[:4];w_=1/(d[o]+.02);return np.array([x,yy,(P[src][o][:,2]*w_).sum()/w_.sum()+pay]),W[j]
        def serit(xs,ys,c,pay):
            Q=[onde(x,yy,pay) for yy in ys for x in xs];n=len(xs);T=[]
            for i in range(len(ys)-1):
                for j in range(n-1):p=i*n+j;T+=[[p,p+n,p+1],[p+1,p+n,p+n+1]]
            q=np.array([a for a,_ in Q]);T=np.array(T);N=ras.normals(q,T)
            if N[:,2].sum()<0:T=T[:,::-1]
            M.ekle(q,T,c,0,np.array([b for _,b in Q]))
        ys=np.linspace(kalca-.2,boyun[1]-1.0,16);serit([-.09,0,.09],ys,hexc(0xb4c8da),.035)
        for yy in np.linspace(kalca+.3,boyun[1]-1.15,7):
            p,w_=onde(0,yy,.075);Pp,T=donel([(.045,-.012),(.045,.012),(.002,.014)],8,[0,0,0]);Pp=np.stack([Pp[:,0],Pp[:,2],Pp[:,1]],1)+p;M.ekle(Pp,dis(Pp,T),hexc(0xf4f2ea),0,np.tile(w_,(len(Pp),1)))
        serit(np.linspace(.42,.92,5),np.linspace(4.05,4.62,5),hexc(0x8fa8c0),.045);serit(np.linspace(.42,.92,5),np.linspace(4.52,4.66,3),hexc(0xb4c8da),.06)
        # yaka
        kabuk(M,[(boyun[1]-.42,.86,.72,.1,16,0),(boyun[1]-.12,.70,.68,.1,20,-.05),(boyun[1]+.12,.62,.64,.12,24,-.1),(boyun[1]+.1,.68,.70,.12,22,-.08),(boyun[1]-.16,.82,.74,.14,24,-.06),(boyun[1]-.32,.92,.72,.22,30,-.2)],hexc(0xb0c4d6),lambda P:agr(P,('Spine2',np.full(len(P),.7)),('Neck',np.full(len(P),.3))),28)
    else:
        # beyaz gömlek, siyah yelek, bol şalvar, puşi
        f=TT[((y[TT]>kalca-.2)|(kw[TT]>.5)).all(1)&(gd[TT]<.6).all(1)&(el[TT]<.62).all(1)];ka=.16+.07*sm(.2,.8,onk)+.03*np.sin(y*6+np.abs(V[:,0])*3)*sm(.2,.8,kw);P=V+Nt*ka[:,None];M.ekle(P,f,np.tile(hexc(0xe9e4d8),(NV,1))*(1-.12*sm(.2,.9,kw)*np.sin(y*6+np.abs(V[:,0])*3)**2)[:,None],0,W)
        ye=f[(W[f][:,:,KOL].sum(2)<.42).all(1)];ye=ye[~((np.abs(V[ye][:,:,0]).max(1)<.30+.2*sm(bel+1,boyun[1],y[ye].mean(1)))&(Nt[ye][:,:,2].mean(1)>.3))];M.ekle(V+Nt*(.25+.16*sm(bel+.6,kalca,y))[:,None],ye,np.tile(hexc(0x1d1c1f),(NV,1))*(1+.15*np.sin(y*5+V[:,2]*4))[:,None],0,W)
        KH=hexc(0x6a6048);P=V.copy();mr=np.stack([np.interp(y,[bilek,diz,kalca],[J('foot.L')[0],J('lowerleg01.L')[0],J('upperleg01.L')[0]])*np.sign(V[:,0]),y,np.interp(y,[bilek,diz,kalca],[J('foot.L')[2],J('lowerleg01.L')[2],J('upperleg01.L')[2]])],1);k=np.interp(y,[bilek-.1,bilek+.45,bilek+1.3,diz,diz+2.4,kalca],[1.15,1.25,1.7,1.62,1.3,1.05])*(1+.05*np.sin(np.arctan2(V[:,2]-mr[:,2],V[:,0]-mr[:,0])*7)*sm(bilek,bilek+1.5,y));P[:,[0,2]]=mr[:,[0,2]]+(V-mr)[:,[0,2]]*k[:,None];P+=Nt*.08
        P[:,1]=np.where(gd>.5,np.maximum(P[:,1],bilek+.02),P[:,1]);ink&=(y[TT]<diz+.35).any(1);M.ekle(P,TT[ink],np.tile(KH,(NV,1))*(1+.08*np.sin(y*4+V[:,0]*3)-.15*np.exp(-((y-bilek)/.4)**2))[:,None],0,W)
        def etk(P):
            y=P[:,1];t=sm(kalca+.3,kalca-2.2,y);t=np.clip((kalca+.4-y)/2.6,0,1);sol=sm(-1.1,1.1,P[:,0]);b=np.clip((diz+1-y)/2.4,0,1)*.45;return agr(P,('Hips',1-t*.95+1e-6),('LUp',t*.95*sol*(1-b)),('RUp',t*.95*(1-sol)*(1-b)),('LLeg',t*.95*sol*b),('RLeg',t*.95*(1-sol)*b))
        b0=ayak-.1;s_=1/(2.66/18.5);R_=[(1.44,.2,.15),(1.36,.24,.18),(1.2,.305,.225),(1.0,.37,.255),(.84,.425,.28),(.7,.445,.275),(.59,.425,.25),(.53,.37,.2),(.51,.3,.15)]
        kabuk(M,[(b0+a*s_,r*s_,q*s_,.0,0,0,1-.03*i) for i,(a,r,q) in enumerate(R_)],KH,etk,56,lambda i,a:.045*np.sin(a*9)*min(1,i/2)+.02*np.sin(a*17+i))
        Q=[(2.545,.01,.012,.06,0,0),(2.535,.07,.08,.06,0,0),(2.5,.122,.142,.062,0,0),(2.475,.146,.172,.066,0,0),(2.45,.157,.184,.066,0,.02),(2.42,.156,.18,.064,0,.03),(2.4,.142,.162,.06,10,.03),(2.375,.148,.164,.055,42,.02),(2.31,.15,.167,.047,48,0),(2.24,.146,.163,.038,44,0),(2.19,.144,.168,.04,24,0),(2.15,.156,.186,.045,0,0),(2.1,.195,.202,.034,0,.03),(2.04,.24,.208,.02,0,.12),(1.98,.254,.204,.006,0,.26),(1.965,.252,.2,.006,0,.27)]
        mor=hexc(0x4a2a78);n=72
        def dalg(i,a):return (.03*np.sin(a*7+i)+.022*np.sin(a*4-i*2))*(i>2)
        P_,T_=kabuk(M,[(b0+a*s_,r*s_,q*s_,cz*s_,ac,sk*s_) for a,r,q,cz,ac,sk in Q],mor,lambda P:(lambda y,:agr(P,('Head',sm(-1.7,-.9,y)+1e-6),('Neck',(1-sm(-1.7,-.9,y))*sm(-2.6,-1.4,y)),('Spine2',1-sm(-2.6,-1.4,y))))(P[:,1]-(b0+2.35*s_)),n,dalg)
        a=np.arctan2(P_[:,0],P_[:,2]);ds=((np.round(a*11).astype(int)+np.round(P_[:,1]*4).astype(int))%2);M.C[-1][:]=mor*np.where(ds,1.35,.7)[:,None]
    # kemer
    if not gel:
        u=np.unique(TT[ink]);u=u[np.abs(y[u]-kalca-.95)<.3]
    M.bitir();M.ayak=ayak-.1;M.B=np.array([J(b) for b in BAS]);return M
def kadin(gel):
    V=govde(1,.1);ayak=V[TB].reshape(-1,3)[:,1].min();J=lambda b,u='head':V[SK['joints'][SK['bones'][b][u]]].mean(0);bel=J('spine04')[1];kalca=J('upperleg01.L')[1];diz=J('lowerleg01.L')[1];bilek=J('foot.L')[1];M=Model();ten=hexc(0xdcae90);sac=hexc(0x3a241a);s_=18.5/2.66;b0=ayak-.1
    boyun,ey=bas_(M,V,1,ten,sac,0,gel);eller(M,V,ten);Nt=ras.normals(V,TT);y=V[:,1];gd=W[:,[KI[k] for k in('LUp','LLeg','LFoot','RUp','RLeg','RFoot')]].sum(1);kw=W[:,KOL].sum(1);onk=W[:,[KI['LFore'],KI['RFore']]].sum(1);el=W[:,[KI['LHand'],KI['RHand']]].sum(1)
    ayakkabi(M,V,ayak,bilek,0,0xeceae6 if not gel else 0x3a1c22,0xc9b8a8 if not gel else 0x1a0e10)
    def etk(P):
        y=P[:,1];t=np.clip((kalca+.4-y)/2.6,0,1)*.95;sol=sm(-1.2,1.2,P[:,0]);b=np.clip((diz+1.2-y)/3.4,0,1)*.6;return agr(P,('Hips',1-t+1e-6),('LUp',t*sol*(1-b)),('RUp',t*(1-sol)*(1-b)),('LLeg',t*sol*b),('RLeg',t*(1-sol)*b))
    if not gel:
        ink=(y[TT]<bel+.3).all(1)&(y[TT]>bilek-.45).all(1)&((V[TT][:,:,2]<J('foot.L')[2]+.62)|(y[TT]>bilek+.7)).all(1)&(kw[TT]<.3).all(1);P=V+Nt*(np.interp(y,[bilek,diz,kalca],[.15,.1,.08])+.02*np.sin(y*9+V[:,2]*5)*np.exp(-((y-diz)/.8)**2))[:,None];P[:,1]=np.where(gd>.5,np.maximum(P[:,1],bilek+.02),P[:,1]);M.ekle(P,TT[ink],np.tile(hexc(0x26324a),(NV,1))*(1+.15*np.exp(-((y-diz-1.6)/1.6)**2)*(Nt[:,2]>.3))[:,None],0,W)
        r=hexc(0xb5483c);f=TT[((y[TT]>kalca+.2)|(kw[TT]>.5)).all(1)&(gd[TT]<.6).all(1)&(el[TT]<.6).all(1)];ka=.13+.05*sm(.3,.9,onk)+.02*np.sin(y*6+np.abs(V[:,0])*3)*sm(.2,.8,kw);P=V+Nt*ka[:,None];M.ekle(P,f,np.tile(r,(NV,1))*(1-.12*sm(.2,.9,kw)*np.sin(y*6+np.abs(V[:,0])*3)**2)[:,None],0,W)
        # tuniğin eteği
        u=np.unique(TT);rk=lambda q:(lambda k:(np.abs(V[k][:,0]).max(),(V[k][:,2].max()-V[k][:,2].min())/2,(V[k][:,2].max()+V[k][:,2].min())/2))(u[(np.abs(y[u]-q)<.22)&(kw[u]<.2)]);sat=[]
        for i,q in enumerate(np.linspace(kalca+.75,kalca-1.9,9)):
            a,b,c=rk(max(q,kalca+.1));sat.append((q,a*1.02+.17+i*.035,b*1.04+.17+i*.04,c,0,0,1-.012*i))
        kabuk(M,sat,r,etk,48,lambda i,a:.018*np.sin(a*8)*i/3)
        kabuk(M,[(boyun[1]-.35,.74,.66,.1,0,0),(boyun[1]-.12,.62,.6,.1,0,0),(boyun[1]-.02,.56,.55,.12,0,0),(boyun[1]-.1,.53,.52,.12,0,0)],r*1.1,lambda P:agr(P,('Spine2',np.full(len(P),.65)),('Neck',np.full(len(P),.35))),28)
        # omuz altına inen saç
        f=TH[(V[TH][:,:,1]>boyun[1]-1.75).all(1)];f=f[~((V[f][:,:,2].max(1)>.55)&(V[f][:,:,1].min(1)<ey+.75)&(np.abs(V[f][:,:,0]).min(1)<.72))];P=V.copy()
        from scipy.sparse import coo_matrix;from scipy.sparse.csgraph import connected_components
        _,lb=connected_components(coo_matrix((np.ones(3*len(f)),(f.ravel(),f[:,[1,2,0]].ravel())),shape=(NV,NV)),False)
        for q in np.unique(lb[np.unique(f)]):
            g_=np.flatnonzero(lb==q);Q=V[g_]
            for i,p in zip(g_,Q):c=Q[np.abs(Q[:,1]-p[1])<.18].mean(0);P[i,[0,2]]=c[[0,2]]+(p-c)[[0,2]]*1.45
        h=np.unique(f);yy=V[:,1];ic=sm(boyun[1]+.6,boyun[1]-1.2,yy);P[:,0]*=1-.12*ic;Nh=ras.normals(V,f);P+=Nh*(.05+.045*np.sin(V[:,0]*11+V[:,2]*3))[:,None];P[:,2]-=.12*ic
        C=np.tile(sac,(NV,1))*(.85+.5*np.sin(V[:,0]*17+V[:,2]*8)**2+.2*np.exp(-((yy-ey-.7)/.25)**2))[:,None];wh=agr(V,('Head',sm(boyun[1]-.5,boyun[1]+.5,yy)+1e-6),('Neck',.4*(1-sm(boyun[1]-.5,boyun[1]+.5,yy))),('Spine2',.6*(1-sm(boyun[1]-.5,boyun[1]+.5,yy))));M.ekle(P,f,C,0,wh);M.ekle(P-Nh*.03,f[:,::-1],C*.45,0,wh)
    else:
        r=hexc(0x14706e);al=hexc(0xe0a93a);kad=hexc(0x3a1030);f=TT[((y[TT]>kalca)|(kw[TT]>.5)).all(1)&(gd[TT]<.6).all(1)&(el[TT]<.6).all(1)];ka=.13+.1*sm(.3,.95,onk)+.02*np.sin(y*6+np.abs(V[:,0])*3)*sm(.2,.8,kw);P=V+Nt*ka[:,None];M.ekle(P,f,np.tile(r,(NV,1))*(1-.14*sm(.2,.9,kw)*np.sin(y*6+np.abs(V[:,0])*3)**2)[:,None],0,W)
        ye=f[(W[f][:,:,KOL].sum(2)<.45).all(1)&(V[f][:,:,1]>bel-.5).all(1)];ye=ye[~((np.abs(V[ye][:,:,0]).max(1)<.36)&(V[ye][:,:,2].mean(1)>.2))];ken=np.zeros(NV,bool);e=np.vstack([ye[:,[0,1]],ye[:,[1,2]],ye[:,[2,0]]]);e.sort(1);uq,ct=np.unique(e,axis=0,return_counts=True);ken[np.unique(uq[ct==1])]=1;C=np.tile(kad,(NV,1))*(1+.25*np.sin(y*4+V[:,2]*5))[:,None];C[ken]=al;M.ekle(V+Nt*.21,ye,C,0,W)
        E=[(1.33,.18,.14,.02,0,0),(1.24,.21,.17,.02,0,0),(1.08,.27,.22,.02,0,0),(.86,.315,.255,.02,0,0),(.62,.35,.29,.015,0,0),(.4,.38,.32,.01,0,0),(.321,.39,.33,.01,0,0),(.319,.391,.331,.01,0,0,al),(.285,.394,.334,.01,0,0,al),(.283,.394,.334,.01,0,0),(.202,.404,.344,.01,0,0),(.2,.404,.344,.01,0,0,al),(.14,.41,.35,.01,0,0,al),(.138,.41,.35,.01,0,0,.7),(.1,.412,.352,.01,0,0,.6)]
        kabuk(M,[(b0+q[0]*s_,q[1]*s_,q[2]*s_,q[3]*s_,q[4],q[5],*q[6:]) for q in E],r,etk,66,lambda i,a:.05*np.sin(a*11+.5)*min(1,i/4)+.012*np.sin(a*23)*min(1,i/4))
        kabuk(M,[(b0+a*s_,rx*s_,rz*s_,.02*s_,0,0) for a,rx,rz in((1.375,.17,.135),(1.365,.198,.16),(1.29,.206,.168),(1.28,.17,.135))],al,lambda P:agr(P,('Hips',np.ones(len(P)))),40)
        B=[(2.378,.01,.012,.05,0,0),(2.368,.06,.07,.05,0,0),(2.338,.107,.124,.052,0,0),(2.293,.13,.15,.052,0,0),(2.264,.134,.154,.05,18,0),(2.22,.135,.154,.045,40,0),(2.15,.132,.152,.038,45,0),(2.08,.124,.144,.03,36,0),(2.03,.127,.152,.035,16,0),(1.99,.147,.17,.035,0,.02),(1.92,.212,.192,.025,0,.05),(1.85,.257,.202,.02,0,.3),(1.82,.264,.202,.012,0,.5)]
        kabuk(M,[(b0+a*s_,rx*s_,rz*s_,cz*s_,ac,sk*s_) for a,rx,rz,cz,ac,sk in B],hexc(0xeee9de),lambda P:(lambda y:agr(P,('Head',sm(-1.7,-.9,y)+1e-6),('Neck',(1-sm(-1.7,-.9,y))*sm(-2.6,-1.4,y)),('Spine2',1-sm(-2.6,-1.4,y))))(P[:,1]-(b0+2.2*s_)),64,lambda i,a:.022*np.sin(a*6+i*.8)*(i>7)+.006*np.sin(a*19)*(i>5))
        kabuk(M,[(b0+a*s_,rx*s_,rz*s_,.052*s_,0,0) for a,rx,rz in((2.302,.11,.13),(2.3,.139,.159),(2.272,.142,.162),(2.27,.11,.13))],al,lambda P:agr(P,('Head',np.ones(len(P)))),44)
    M.bitir();M.ayak=ayak-.1;M.B=np.array([J(b) for b in BAS]);return M
if __name__=='__main__':
    OY='/home/claude/carkci/urfa-city/';MS=[erkek(0),erkek(1),kadin(0),kadin(1)];parca=[];bas=[];olcek=2.66/18.5
    def yaz(a):b=a.tobytes();parca.append(b+b'\0'*(-len(b)%4))
    from gor import ciz,oku
    h,eski=oku('/home/claude/halk/halk.bin');gor=[]
    for M,p in zip(MS,(0,0,1,1)):
        P=(M.P-[0,M.ayak,0])*olcek;lo=P.min(0);sc=(P.max(0)-lo).max()/65535;ix=np.argsort(-M.W,1)[:,:4];w=np.take_along_axis(M.W,ix,1);w/=w.sum(1,keepdims=True);wb=np.round(w*255).astype(int);wb[:,0]+=255-wb.sum(1)
        nb=np.hstack([np.round(M.N*127),0*ix[:,:1]]).astype(np.int8);cb=np.hstack([np.clip(np.round(M.C*127),0,255),0*ix[:,:1]]).astype(np.uint8);bas.append(dict(v=len(P),i=int(M.T.size),lo=lo.tolist(),s=sc,poz=p))
        yaz(np.round((P-lo)/sc).astype('<u2'));yaz(nb);yaz(cb);yaz(ix.astype(np.uint8));yaz(wb.astype(np.uint8));yaz(M.T.astype('<u2'));gor.append(dict(P=P,nb=nb,cb=cb,ix=ix,w=wb,near=M.T,far=M.T,K=eski[p]['K']))
    hd=json.dumps(dict(m=bas)).encode();hd+=b' '*(-(4+len(hd))%4);open(OY+'kisi.bin','wb').write(struct.pack('<I',len(hd))+hd+b''.join(parca));print([(b['v'],b['i']//3) for b in bas],sum(map(len,parca))//1024,'KB')
    S=lambda k,y,n=720:np.hstack([ciz(m,k,y,(1,1,1),(1,1,1),n) for m in gor])
    cv2.imwrite('/tmp/w/ki.png',np.vstack([S(44,.35),np.hstack([S(6,2.7)])]))
    B=[ciz(m,44,.3,(1,1,1),(1,1,1),2600)[200:900,560:1060] for m in gor];cv2.imwrite('/tmp/w/ki2.png',np.hstack(B))
