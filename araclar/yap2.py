import sys,os
KOD=open('yap.py').read();exec(KOD[:KOD.index("SP=[('Hips'")].replace("atlas=np.zeros","atlas=np.zeros"))
import kafa
FULL=cv2.imread('/mnt/user-data/uploads/f8a3fbad-image.png').astype(np.float32)
BOX=[(20,205),(420,545),(578,750),(788,910)] # önden, soldan(sola bakar), arkadan, sağdan
top=FULL[30:470];AL=np.full((520,1536,3),255,np.float32);AL[30:470]=top;SB=AL.copy();SB[:]=255
for x0,x1 in BOX: # lacivert satırı kum satırının üstüne hizala
    a=(top[:,x0:x1].min(2)<215).astype(np.float32);best=(-1,)
    for dy in range(484,496):
        for dx in range(-5,6):
            b=(FULL[30+dy:470+dy,x0+dx:x1+dx].min(2)<215);m=min(len(a),len(b));s=(a[:m]*b[:m]).sum();best=max(best,(s,dy,dx))
    print('hiza',best,a.sum());_,dy,dx=best;b=FULL[30+dy:470+dy,x0+dx:x1+dx];SB[30:30+len(b),x0:x1]=b
def sharpen(i):return i
kafa.IMG=AL
R=dict(govde=(0,0,768,330),kol0=(768,0,128,330),kol1=(896,0,128,330),kafa=(0,330,300,300),kask=(300,330,340,200),kulak=(300,530,100,100),kulak1=(400,530,100,100),yaka=(500,530,140,60),kalca=(640,330,384,170),bacak0=(640,500,192,330),bacak1=(832,500,192,330),bot0=(0,630,300,160),bot1=(300,630,300,160),el=(0,790,200,234),saft0=(200,790,110,110),saft1=(310,790,110,110),kilif=(420,790,220,140),siyah=(960,960,60,60),kutu=(200,900,120,100),bilek=(320,930,100,60))
exec(KOD[KOD.index("SP=[('Hips'"):KOD.index("zr=lambda")])
S_=.465;TH=np.radians(13)
zr=lambda r:np.interp(r,[50,110,138,245,268,328,400,446],[184,156,147.9,98,86.5,57.5,21,0])
rf=tab((0,467),(110,467),(140,474),(245,480),(500,480))
Yb=lambda Z,r:(rf(r)-Z)*.45
sg=lambda s,e:np.sign(s)*np.abs(s)**e
L_=lambda Z:1328-Z
def yan(x,a,b):
    return np.where(x<a,a+np.minimum(a-x,14),np.where(x>b,b-np.minimum(x-b,14),x))
def mix(ws,cs,lim=212):
    ws=[w*np.clip((lim-c.min(1))/20,0,1)+1e-7*(c.min(1)<lim) for w,c in zip(ws,cs)];s=sum(ws)+1e-10;return sum(w[:,None]*c for w,c in zip(ws,cs))/s[:,None]
def torsow(P):
    w=blendw(P[:,2],SP)
    for i,p in enumerate(P):
        k=np.clip((abs(p[0])-13)/8,0,1)*np.clip((p[2]-138)/8,0,1)*.5
        if k>0:w[i]={b:v*(1-k) for b,v in w[i].items()};w[i]['LeftShoulder' if p[0]<0 else 'RightShoulder']=k
    return w
# --- gövde + yelek ---
ga=tab((103,17),(107,25),(112,36),(117,42),(124,45),(135,44),(150,40),(163,38),(168,40),(174,42),(202,42),(206,39),(212,36),(216,35))
gb=tab((103,500),(107,503),(113,505),(120,508),(126,513),(135,520),(145,525),(160,527),(174,527),(177,529),(206,528),(211,523),(214,511),(216,510));gf=tab((103,468),(107,465),(113,463),(120,461),(130,455),(140,450),(150,446),(165,444),(168.5,437),(202,436),(206,444),(212,449),(216,450))
rows=np.array([103,105,107,110,113,117,121,126,131,137,144,152,160,165,167,169,172,176,180,186,192,198,202,204,206.5,209,212,216.]);M=57;ph=np.linspace(-np.pi,np.pi,M);EG=.62
def gp(r,p):
    X=ga(r)*sg(np.sin(p),EG);c=(gb(r)+gf(r))/2;Z=c-(gb(r)-gf(r))/2*sg(np.cos(p),EG);
    # cephane ceplerinin çıkıntısı ortada, yanlara doğru kaybolur; cepler arasında oluk
    k=np.clip((r-166)/2,0,1)*np.clip((204-r)/2,0,1);f=np.cos(p)>0;xx=(X+27)%18;ol=np.clip(1-np.abs(xx-0)/1.6,0,1)+np.clip(1-np.abs(xx-18)/1.6,0,1)
    Z=Z+np.where(f&(np.abs(X)<30),k*ol*3.2,0)-np.where(~f&(np.abs(X)<24),k*0,0);return X,Z
r2,p2=[a.ravel() for a in np.meshgrid(rows,ph,indexing='ij')];X,Z=gp(r2,p2);P=np.stack([-X*.46,Yb(Z,r2),zr(r2)],1);C=np.stack([0*X,Yb((gb(r2)+gf(r2))/2,r2),P[:,2]],1)
add(P,outward(P,grid(len(rows),M),C),np.stack([(p2+np.pi)/2/np.pi,(r2-103)/113],1),torsow(P),'govde')
fl=tab((103,96),(113,86),(120,80),(130,72),(150,73),(165,72),(175,69),(204,69),(210,72),(216,76));fr_=tab((103,128),(113,132),(120,140),(130,146),(150,143),(165,145),(175,149),(204,151),(210,147),(216,146))
kl=tab((103,650),(113,634),(120,626),(135,634),(150,634),(165,630),(175,626),(204,624),(210,634),(216,636));kr=tab((103,680),(113,694),(120,703),(135,694),(150,696),(165,700),(175,704),(204,705),(210,696),(216,694))
def gt(u,v):
    r=103+v*113;p=(u*2-1)*np.pi;X,Z=gp(r,p);D=(gb(r)+gf(r))/2-Z;x=yan(109+X*.974-D*.225,fl(r),fr_(r));b=yan(665-X*.97,kl(r),kr(r))
    # yan yüzler: kolun kapattığı yer; önden görünen en yakın şeritten
    cf=np.cos(p-TH*.7);return mix([np.clip(cf+.1,0,1)**1.5,np.clip(-np.cos(p)+.1,0,1)**1.5],[samp(x,np.maximum(r,112)),samp(b,np.maximum(r,108)+1)],180)
JOBS=[('govde',gt)]
# --- gömlek yakası ---
ph=np.linspace(-np.pi,np.pi,33)
def ring(p,l):
    f=np.cos(p);t0=np.where(f>0,106+16*f**2,106-5*f**2*1);b0=np.where(f>0,113+17*f**2,113-4*f**2);r=t0*(1-l)+b0*l
    a=(17.5+1.5*l*1.0)*(1+.28*l);d=np.where(f>0,(17+2*l),(18+1*l));return a*np.sin(p),r,484-d*f*np.where(f>0,1.05,1)-3*0
LP=[(0,-1.6),(0,0),(.3,1),(.7,1),(1,1.5)];P=[];uv=[]
for k,(l,o) in enumerate(LP):
    X,r,Z=ring(ph,l);P.append(np.stack([-(X+o*np.sin(ph))*.46,Yb(Z-o*np.cos(ph),r),zr(r)+(0 if k else -1.2)],1));uv.append(np.stack([(ph+np.pi)/2/np.pi,0*ph+k/4],1))
P=np.vstack(P);cen=np.tile([[0,Yb(484,106),0]],(len(P),1))*[1,1,0]+P*[0,0,1];add(P,outward(P,grid(5,33),cen),np.vstack(uv),[{'Neck':.45,'Spine2':.55} if z>153 else {'Spine2':1.} for z in P[:,2]],'yaka')
def yt(u,v):
    p=(u*2-1)*np.pi;X,r,Z=ring(p,np.clip(v*1.2-.2,.08,.95));D=484-Z;f=np.cos(p);s=np.sin(p);o=mix([np.clip(f,0,1)**2,np.clip(-f,0,1)**2,np.clip(s,0,1)**2*np.clip(1-f*1.7,0,1),np.clip(-s,0,1)**2*np.clip(1-f*1.7,0,1)],[samp(109+X*.9-D*.225,r),samp(665-X*.95,r+1),samp(Z,r),samp(L_(Z),r+2)]);return o
JOBS.append(('yaka',yt))
# --- kollar ---
T_=lambda r:(r-138)*.4637;Rw=lambda t:t/.4637+138
co=[tab((122,82),(130,66),(140,61),(150,58),(165,57),(180,54),(190,50),(200,46),(210,44),(220,45),(237,42)),tab((122,150),(130,166),(140,173),(150,177),(165,178),(180,182),(190,184),(200,185),(210,184),(217,182),(222,180),(237,179))]
ci=[tab((122,92),(130,84),(150,76),(165,72),(180,70),(195,68),(205,66),(215,65),(220,62),(237,54)),tab((122,140),(130,146),(150,142),(165,146),(180,152),(195,155),(205,156),(215,159),(222,161),(237,162))]
bo_t=[tab((122,692),(130,709),(140,718),(150,723),(165,728),(180,731),(190,733),(200,735),(210,736),(217,735),(222,734),(239,733)),tab((122,632),(130,616),(140,609),(150,604),(165,600),(180,598),(190,595),(200,593),(210,592),(217,594),(222,594),(239,595))]
bi_t=[tab((122,680),(130,690),(150,696),(165,702),(180,707),(195,708),(205,708),(215,713),(220,715),(239,719)),tab((122,645),(130,636),(150,632),(165,627),(180,625),(195,621),(205,620),(215,616),(220,614),(239,606))]
sfw=tab((122,473),(135,466),(150,468),(165,470),(180,471),(200,470),(210,468),(219,473),(225,468),(237,463));sbk=tab((122,496),(135,508),(150,507),(165,505),(180,504),(200,499),(210,497),(219,494),(225,489),(237,480))
ks=np.array([-8.4,-7.8,-6.4,-4,-1,2,5,8,11,14,17,20,23,26,29,31,32.5,34.5,36,36.9,37,38,40,42,44,46,47.2]);M=21;ph=np.linspace(0,2*np.pi,M)
rxT=tab((0,6.3),(6,6.4),(14,6.2),(23,6.3),(29,6.3),(31.5,6.6),(36.9,6.5),(37,4.6),(42,4.2),(47.2,3.5));ryT=tab((0,8.2),(6,8.4),(14,7.8),(23,7.3),(29,6.7),(31.5,6.9),(36.9,6.3),(37,5),(42,4.5),(47.2,3.8))
for side,sn in((0,1),(1,-1)):
    nm='Right' if sn>0 else 'Left';S=pos[nm+'Arm'];d=pos[nm+'ForeArm']-S;d/=np.linalg.norm(d);e2=np.array([0,1.,0]);e1=np.cross(e2,d);e1*=np.sign(e1[0]*sn)
    t2,p2=[a.ravel() for a in np.meshgrid(ks,ph,indexing='ij')];cap=np.sqrt(np.clip(1-(np.minimum(t2,0)*.99/8.5)**2,0,1));C=S+np.where(t2<0,t2*.78,t2)[:,None]*d;P=C+(rxT(t2)*cap*np.sin(p2))[:,None]*e1+(ryT(t2)*cap*np.cos(p2))[:,None]*e2;w=[]
    for t in t2:
        if t<5:k=np.clip((5-t)/12,0,1)*.6;w.append({nm+'Shoulder':k,nm+'Arm':1-k})
        else:k=np.clip((t-23.16)/9+.5,0,1);k=k*k*(3-2*k);h=np.clip((t-44)/6,0,1)*.5;w.append({nm+'Arm':1-k,nm+'ForeArm':k*(1-h),nm+'Hand':k*h})
    add(P,outward(P,grid(len(ks),M),C),np.stack([p2/2/np.pi,(t2+8.4)/55.6],1),w,'kol%d'%side)
    def st(u,v,side=side):
        t=v*55.6-8.4;r=np.maximum(Rw(t),123);p=u*2*np.pi;o=np.sin(p);f=np.cos(p);m=lambda a,b,s:(a+b)/2+(b-a)/2*s*.84;q=p+(TH if side==0 else -TH)*-1
        F=samp(m(ci[side](r),co[side](r),np.sin(q)),r-np.interp(r,[200,219,237],[0,2,1]));K=samp(m(bi_t[side](r),bo_t[side](r),o),r+1);zz=m(sbk(r),sfw(r),f);Q=samp(zz if side==1 else L_(zz),r+(0 if side==1 else 1))
        return mix([np.clip(np.cos(q),0,1)**2+.004,np.clip(-f,0,1)**2+.004,np.clip(o,0,1)**2+.25*np.clip(-o,0,1)**2],[F,K,Q],275)
    JOBS.append(('kol%d'%side,st))
    # eldiven bileği
    kb=np.array([45.6,46,48.5,51,51.4]);t2,p2=[a.ravel() for a in np.meshgrid(kb,ph,indexing='ij')];C=S+t2[:,None]*d;P=C+(np.repeat([3.2,4.3,4.4,4.2,3.2],M)*np.sin(p2))[:,None]*e1+(np.repeat([3.6,4.8,4.9,4.8,3.6],M)*np.cos(p2))[:,None]*e2
    add(P,outward(P,grid(5,M),C),np.stack([p2/2/np.pi,np.repeat(np.linspace(0,1,5),M)],1),[{nm+'Hand':.8,nm+'ForeArm':.2}]*len(P),'bilek')
JOBS.append(('bilek',lambda u,v:samp(172+np.sin(u*2*np.pi)*5,239+v*9)))
# --- kemer + kalça ---
pa=tab((208,33),(211,36),(214,44.5),(234,45.5),(239,43),(243,43),(262,43.5),(272,43));pbk=tab((208,508),(213,515),(231,516),(236,513),(250,513),(262,507),(272,503));pfr=tab((208,452),(213,444),(231,443),(238,449),(255,451),(272,452))
rk=np.array([208,211,214,219,225,231,234,237,240,244,250,257,264,269,273,276.]);sc=np.array([1.]*13+[.97,.84,.45]);M=45;ph=np.linspace(-np.pi,np.pi,M);E2=.66
def kp_(r,p):
    X=pa(r)*sg(np.sin(p),E2);
    # yan ceplerin çıkıntısı yalnız yanlarda: önde ve arkada kemer düz
    k=np.clip((r-212)/2,0,1)*np.clip((241-r)/3,0,1);X=X*(1-.0*k);Zc=(pbk(r)+pfr(r))/2;Z=Zc-(pbk(r)-pfr(r))/2*sg(np.cos(p),E2)*(1-.07*k*(np.abs(X)<20));return X,Z,Zc
r2,p2=[a.ravel() for a in np.meshgrid(rk,ph,indexing='ij')];s2=np.repeat(sc,M);X,Z,Zc=kp_(r2,p2);X=X*s2;Z=Zc+(Z-Zc)*np.where(s2<.9,s2,1);P=np.stack([-X*.45,Yb(Z,r2),zr(np.minimum(r2,270))-np.maximum(0,r2-270)*.45],1);C=np.stack([0*X,Yb(Zc,r2),0*X+97],1);w=[]
for x,y_,z in P:k=np.clip((97-z)/12,0,1)*.6;l=np.clip(.5-x/8,0,1);w.append({'Hips':1-k,'LeftUpLeg':k*l,'RightUpLeg':k*(1-l)})
add(P,outward(P,grid(len(rk),M),C),np.stack([(p2+np.pi)/2/np.pi,(np.minimum(r2,272)-208)/64],1),w,'kalca')
hl=tab((208,74),(213,64),(238,64),(243,69),(272,68));hr=tab((208,148),(213,153),(238,153),(242,142),(272,144));al_=tab((208,636),(213,621),(238,621),(243,624),(272,620));ar_=tab((208,694),(213,708),(238,708),(243,704),(272,702))
def pt(u,v):
    r=208+v*64;p=(u*2-1)*np.pi;X,Z,Zc=kp_(r,p);D=Zc-Z;x=yan(109+X*.974-D*.225,hl(r),hr(r));b=yan(665-X*.97,al_(r),ar_(r));rr=np.where(r>255,255+(r-255)*.45,r);return mix([np.clip(np.cos(p-TH*.7)+.15,0,1)**1.5,np.clip(-np.cos(p)+.15,0,1)**1.5],[samp(x,rr),samp(b,np.where(r>262,262+(r-262)*.6,r)+1)],180)
JOBS.append(('kalca',pt))
# --- bacaklar ---
rl=np.array([252,260,268,278,288,298,308,315,320,326,332,338,345,350,358,368,378,385,391,396,401,404,406.]);
lo_=[tab((252,67),(290,66),(305,66),(320,63.5),(330,64),(345,66),(360,66),(375,68),(385,67),(392,67),(406,70)),tab((252,150),(268,152),(280,156),(290,158),(303,156),(320,155),(335,159),(350,163),(365,167),(380,167),(390,170),(400,167),(406,160))]
li_=[tab((252,107),(290,106),(300,105),(320,101),(335,100),(350,102),(370,101),(385,101),(392,99),(406,96)),tab((252,107),(268,108),(280,111),(300,117),(320,121),(335,125),(350,128),(370,132),(385,135),(406,137))]
bo2=[tab((252,703),(300,704),(320,706),(330,708),(345,711),(360,714),(380,713),(395,715),(406,710)),tab((252,620),(280,615),(300,615),(305,618),(320,620),(340,617),(360,613),(380,614),(393,611),(406,614))]
bi2=[tab((252,665),(270,665),(290,668),(305,671),(320,675),(335,678),(360,679),(380,681),(395,682),(406,685)),tab((252,664),(270,662),(290,660),(305,657),(320,652),(335,648),(350,648),(375,647),(390,645),(406,642))]
lf=tab((252,451),(285,453),(305,455),(312,455),(318,453),(335,455),(348,461),(352,464),(365,466),(380,468),(394,465),(404,470),(406,473));lb=tab((252,508),(268,503),(285,498),(300,495),(320,494),(340,497),(360,500),(380,501),(395,503),(404,500),(406,497))
aw=tab((252,7.4),(262,8.1),(272,9.3),(290,9.2),(305,8.9),(320,8.8),(335,8.4),(350,8.2),(370,7.9),(385,8),(394,8.3),(403,7.4),(406,6.2));M=23;ph=np.linspace(0,2*np.pi,M)
zl=lambda r:np.interp(r,[252,268,328,406],[94,86.5,57.5,19.5])
for side,sn in((0,1),(1,-1)):
    nm='Right' if sn>0 else 'Left';H,K,F_=[pos[nm+k] for k in('UpLeg','Leg','Foot')];r2,p2=[a.ravel() for a in np.meshgrid(rl,ph,indexing='ij')];z=zl(r2);cx=np.interp(z,[F_[2],K[2],H[2]],[F_[0],K[0],H[0]]);cy=np.interp(z,[F_[2],K[2],H[2]],[F_[1]+1.2,K[1]+.4,H[1]+.3]);b=(lb(r2)-lf(r2))/2*.445*np.interp(r2,[252,273],[.72,1])
    kp1=np.exp(-((r2-332)/12)**4)*np.clip(np.cos(p2),0,1)**1.5*1.3
    P=np.stack([cx+sn*aw(r2)*sg(np.sin(p2),.88),cy+(b+kp1)*sg(np.cos(p2),.88),z],1);C=np.stack([cx,cy,z],1);w=[]
    for q_ in z:h=np.clip((q_-88)/9,0,1)*.45;k=np.clip((K[2]-q_)/11+.5,0,1);k=k*k*(3-2*k);w.append({'Hips':h,nm+'UpLeg':(1-k)*(1-h),nm+'Leg':k})
    add(P,outward(P,grid(len(rl),M),C),np.stack([p2/2/np.pi,(r2-252)/154],1),w,'bacak%d'%side)
    def lt(u,v,side=side):
        r=252+v*154;p=u*2*np.pi;o=np.sin(p);f=np.cos(p);q=p+(-TH if side==0 else TH);m=lambda a,b,s:(a+b)/2+(b-a)/2*s*.84;ra=np.interp(r,[252,330,406],[252,328,395 if side==0 else 398]);rb=np.interp(r,[252,330,406],[252,331,403]);ra=np.maximum(ra,262);rb=np.maximum(rb,266)
        F=samp(m(li_[side](ra),lo_[side](ra),np.sin(q)),ra);K_=samp(m(bi2[side](rb),bo2[side](rb),o),rb);rs=np.minimum(np.maximum(r,287),403);zz=m(lb(rs),lf(rs),f);Q=samp(zz if side==1 else L_(zz),rs+(0 if side==1 else 1))
        return mix([np.clip(np.cos(q),0,1)**2+.004,np.clip(-f,0,1)**2+.004,np.abs(o)**2*np.where(o>0,1,.6)*np.clip((r-(301 if side==0 else 284))/6,0,1)],[F,K_,Q],240)
    JOBS.append(('bacak%d'%side,lt))
    # bot konçu
    kz=np.array([22.5,20,17,14,11.5]);z,p3=[a.ravel() for a in np.meshgrid(kz,ph,indexing='ij')];cx=np.full(len(z),F_[0]);cy=np.full(len(z),F_[1]);P=np.stack([cx+sn*6.*np.sin(p3),cy+6.7*np.cos(p3)+np.where((np.cos(p3)>0)&(z<13),1.2*np.cos(p3),0),z],1);C=np.stack([cx,cy,z],1)
    add(P,outward(P,grid(5,M),C),np.stack([p3/2/np.pi,(22.5-z)/11],1),[{nm+'Leg':np.clip((z_-14)/8,0,1)*.7+.05,nm+'Foot':.95-np.clip((z_-14)/8,0,1)*.7} for z_ in z],'saft%d'%side)
    def sht(u,v,side=side):
        p=u*2*np.pi;o=np.sin(p);f=np.cos(p);r=401+v*15;m=lambda a,b,s:(a+b)/2+(b-a)/2*s*.8;F=samp(m(142,163,o*(1 if side else -1)),r+1);K_=samp(m(616,636,-o) if side==1 else m(689,709,o),r+4);zz=m(499,472,f);Q=samp(zz if side==1 else L_(zz),r+6);return mix([np.clip(f,0,1)**2+.004,np.clip(-f,0,1)**2+.004,np.abs(o)**2],[F,K_,Q])
    JOBS.append(('saft%d'%side,sht))
# --- botlar (soldan görünüş: burun solda) ---
bt=tab((0,424),(2,412),(8,408),(20,407),(27,409),(33,417),(40,424),(47,429),(55,433),(61,435),(65,438),(67.5,442));bw=tab((0,9.5),(3,12),(12,13),(25,13),(38,14.5),(50,16),(58,15.5),(63,13),(66,9),(67.5,4))
Zb=np.array([-.4,0,1.5,5,11,18,25,31,37,43,49,55,60,63.5,65.8,67.2,67.6]);M=19;al=np.linspace(0,1,M)
for side,sn in((0,1),(1,-1)):
    nm='Right' if sn>0 else 'Left';F_=pos[nm+'Foot'];P=[];uv=[]
    for i,z in enumerate(Zb):
        h=(446.5-bt(z))*.44;wd=bw(z)*.42;e=i in(0,len(Zb)-1)
        if e:wd*=.25;h*=.6
        an=np.interp(al,[0,.12,.2,.8,.88,1],[0,0,0,1,1,1])*np.pi;x=np.cos(an)*wd*np.where((al<.13)|(al>.87),1.07,1);sh=min(3.4,h*.6);zz=np.where(al<=.12,al/.12*sh,np.where(al>=.88,(1-al)/.12*sh,np.sin(an)**.75*(h-sh)+sh))
        # bileğe doğru daralır
        x=x*(1-.22*np.clip((zz-9)/6,0,1));P.append(np.stack([F_[0]+sn*x+sn*np.interp(z,[10,67],[0,1.8]),np.full(M,z*.45-10.2),np.clip(zz,1.0 if e else 0,None)],1));uv.append(np.stack([np.full(M,(z+.4)/68),al],1))
    P=np.vstack(P);C=np.stack([np.full(len(P),F_[0]),P[:,1],np.full(len(P),5.)],1);T=outward(P,grid(len(Zb),M),C);w=[]
    for y in P[:,1]:k=np.clip((y-9.5)/6,0,1);w.append({nm+'Foot':1-k,nm+'ToeBase':k})
    add(P,T,np.vstack(uv),w,'bot%d'%side)
    for i_ in(0,len(Zb)-1):
        cc=P[i_*M:(i_+1)*M];S=np.vstack([cc,cc.mean(0)[None]]);T=np.array([[a_,a_+1,M] for a_ in range(M-1)]+[[M-1,0,M]]);nn=np.cross(S[T[:,1]]-S[T[:,0]],S[T[:,2]]-S[T[:,0]])[:,1].sum();T=T if (nn<0)==(i_==0) else T[:,::-1];add(S,T,np.tile([[.03 if i_==0 else .97,.12]],(M+1,1)),[w[i_*M]]*(M+1),'bot%d'%side)
    E=P.reshape(len(Zb),M,3);S=np.vstack([E[:,0],E[:,-1]]);T=grid(2,len(Zb));nn=np.cross(S[T[:,1]]-S[T[:,0]],S[T[:,2]]-S[T[:,0]]);add(S,T if nn[:,2].sum()<0 else T[:,::-1],np.tile([[.5,.5]],(len(S),1)),w[::M]*2,'siyah')
    def ft(u,v,side=side):
        z=np.clip(u*68-.4,1.2,59.5);k=1-np.abs(v*2-1);t=bt(z)+4;s=np.interp(z,[0,30,67],[446,447,447.5]);r=np.where(k<.24,s+(436-s)*k/.24*1.0,436+(np.minimum(t,434)-436)*np.sin(np.clip(k-.24,0,1)/.76*np.pi/2)**.8);x=500-z
        c=samp(x,r);return np.where(c.min(1)[:,None]>112,np.array([[50,50,54]]),np.minimum(c,125))
    JOBS.append(('bot%d'%side,ft))
# --- kutu parçalar (kılıf, kask önü, telsiz) ---
def box(c,h,region,uvb,w,tap=.88):
    """c merkez, h yarı ölçü (x,y,z); uvb: bölgede yüz dikdörtgenleri {yüz:(u0,v0,u1,v1)}"""
    for (ax_,sg_),(u0,v0,u1,v1) in uvb.items():
        o=[a for a in(0,1,2) if a!=ax_];Q=[]
        U=[]
        for a,b in((-1,-1),(1,-1),(1,1),(-1,1)):
            p=np.zeros(3);p[ax_]=sg_*h[ax_];p[o[0]]=a*h[o[0]]*(tap if ax_!=2 or 1 else 1);p[o[1]]=b*h[o[1]]*tap;Q.append(p);
            hor=a;ver=b if ax_!=2 else b;U.append([u0+(u1-u0)*(hor+1)/2,v0+(v1-v0)*(1-ver)/2])
        inn=np.array(Q)*1.0;out=[]
        n=len(Q);P=np.array(Q)+c;T=np.array([[0,1,2],[0,2,3]]);nn=np.cross(P[1]-P[0],P[2]-P[0])[ax_];T=T if nn*sg_>0 else T[:,::-1];add(P,T,np.array(U),w*n,region)
        # pah: her kenardan gövdeye
        for i in range(4):
            j=(i+1)%4;A0,B0=np.array(Q[i]),np.array(Q[j])
            def back(p):
                q=np.sign(p)*h*np.array([1,1,1.]);q[ax_]=sg_*h[ax_]*tap;return q
            S=np.array([A0,B0,back(B0)*.985,back(A0)*.985])+c;T=np.array([[0,1,2],[0,2,3]]);nn=np.cross(S[1]-S[0],S[2]-S[0]);T=T if nn@(S.mean(0)-c)>0 else T[:,::-1];add(S,T,np.array([U[i],U[j],U[j],U[i]]),w*4,region)
RU=pos['RightUpLeg']
box(np.array([RU[0]+11.2,RU[1]+2,83.5]),np.array([3.2,5.6,11.5]),'kilif',{(0,1):(0,0,.45,1),(1,1):(.5,0,.72,1),(1,-1):(.76,0,.98,1),(2,1):(.05,.05,.4,.12),(2,-1):(.05,.9,.4,.97)},[{'RightUpLeg':1.}])
def kf(u,v):
    r=250+v*51;r=262+v*34;a=samp(847.5+np.clip(u/.45,0,1)*np.where(r<283,11,20),r);b=samp(56.5+np.clip((.72-u)/.22,0,1)*5.5,r);c=samp(709+np.clip((u-.76)/.22,0,1)*5.5,r+2);return np.where((u<.47)[:,None],a,np.where((u<.74)[:,None],b,c))
JOBS.append(('kilif',kf))
hy=lambda Z:(467-Z)*.45;hz=lambda r:156+(110-r)*.465
box(np.array([0,hy(454),hz(64)]),np.array([3.3,2.,3.4]),'kutu',{(1,1):(0,0,.88,1),(0,1):(.95,.2,.98,.8),(0,-1):(.95,.2,.98,.8),(2,1):(.95,.2,.98,.8),(2,-1):(.95,.2,.98,.8)},[{'Head':1.}])
JOBS.append(('kutu',lambda u,v:np.where((u>.9)[:,None],np.array([[44,46,48]]),samp(113.5-np.minimum(u/.88,1)*13,58+v*12))))
box(np.array([0,hy(503),hz(77)]),np.array([3.6,1.4,3.]),'kutu',{(1,-1):(0,0,.88,1),(0,1):(.95,.2,.98,.8),(0,-1):(.95,.2,.98,.8),(2,1):(.95,.2,.98,.8),(2,-1):(.95,.2,.98,.8)},[{'Head':1.}])
# --- kask ---
M=41;ph=np.linspace(-np.pi,np.pi,M);fk=np.array([0.02,.12,.25,.4,.55,.7,.82,.92,1,1.0,.985])
rim=lambda p:np.where(np.cos(p)>0,82-4.5*np.cos(p)**2,82+8*np.cos(p)**2)
def kaskp(k,p):
    a=k*np.pi/2;f=np.cos(p);R0=82.;tp=51.5;s=np.sin(a);r=tp+(rim(p)-tp)*(1-np.cos(a))**.95;X=24.3*s**.92*np.sin(p);d=np.where(f>0,25.5,26.5);Z=478.5-d*s**.92*f;br=np.clip((k-.9)/.1,0,1)*np.clip(f,0,1)**2*4.5;return X,r,Z-br
k2,p2=[a.ravel() for a in np.meshgrid(fk,ph,indexing='ij')];X,r,Z=kaskp(k2,p2);ic=np.repeat([1]*9+[.93,.9],M);X=X*ic;Z=478.5+(Z-478.5)*ic;r=r-np.repeat([0]*9+[0,5],M);P=np.stack([-X*.465,hy(Z),hz(r)],1);C=np.tile([[0,hy(478.5),hz(80)]],(len(P),1))
add(P,outward(P,grid(9,M),C[:9*M]) if 0 else outward(P,grid(11,M)[np.isin(np.arange(2*(10*(M-1)))%(10*(M-1)),np.arange(8*(M-1)))],C),np.stack([(p2+np.pi)/2/np.pi,np.minimum(k2,.985)],1),[{'Head':1.}]*len(P),'kask')
T=grid(11,M);m_=(T.min(1)>=8*M);T=T[m_];nn=np.cross(P[T[:,1]]-P[T[:,0]],P[T[:,2]]-P[T[:,0]]);T=T if (nn*(P[T].mean(1)-C[0])).sum()<0 else T[:,::-1];add(P,T,np.tile([[.5,.5]],(len(P),1)),[{'Head':1.}]*len(P),'siyah')
def kt(u,v):
    p=(u*2-1)*np.pi;X,r,Z=kaskp(np.clip(v,.03,.965),p);D=478.5-Z;s=np.sin(p);f=np.cos(p);k=np.clip(v,.0,1);ins=.95;up=np.maximum(r,56)
    F=samp(110+X*.93-D*.16*np.clip(v,0,1),np.maximum(r-1,53.5));S1=samp(478.5+(Z-478.5)*.93,np.maximum(r,56)+.5);S2=samp(L_(478.5+(Z-478.5)*.93),np.maximum(r,56)+2);B=samp(665-X*.93,np.maximum(r,55)+.5);return mix([np.clip(f,0,1)**2,np.clip(s,0,1)**2,np.clip(-s,0,1)**2,np.clip(-f,0,1)**2],[F,S1,S2,B])
JOBS.append(('kask',kt))
# --- kulaklıklar ---
for side,sn in((0,1),(1,-1)):
    M=17;ph=np.linspace(0,2*np.pi,M);P=[];uv=[]
    for d_,s in((17,1.0),(22.5,1.06),(25.5,.95),(27.3,.72),(27.8,.35),(27.8,.02)):P.append(np.stack([np.full(M,sn*d_*.465),hy(477.5)+np.cos(ph)*s*4.3,hz(87.5)+np.sin(ph)*s*5.0],1));uv.append(np.stack([.5+np.cos(ph)*s*.45*(1 if side==0 else -1),.5-np.sin(ph)*s*.45],1))
    P=np.vstack(P);C=np.tile([[sn*18*.465,hy(477.5),hz(87.5)]],(len(P),1));add(P,outward(P,grid(6,M),C),np.vstack(uv),[{'Head':1.}]*len(P),'kulak' if side==0 else 'kulak1')
JOBS+= [('kulak',lambda u,v:samp(851+(u-.5)*20,90+(v-.5)*23)),('kulak1',lambda u,v:samp(477.5+(u-.5)*20,87.5+(v-.5)*23)),('siyah',lambda u,v:np.tile([[20,20,20]],(len(u),1)))]
# --- yüz ---
c0=[(0,9.12,.5),(0,8.9,1.28),(0,8.5,1.47),(0,8.15,1.52),(0,8.0,1.48),(0,7.62,1.7),(0,7.5,1.55),(0,7.33,1.54),(0,7.3,1.45),(0,7.22,1.49),(0,7.0,1.46),(0,6.9,1.35),(0,6.85,1.2),(0,6.75,.95),(0,6.2,.8),(0,8.3,-.5),(0,7.8,-.42),(0,7.4,-.22),(0,6.9,-.22),(.3,8.0,1.4),(.44,7.98,1.33),(.16,7.97,1.4),(.35,8.15,1.42),(.15,7.58,1.47),(.24,7.28,1.32),(.55,7.8,1.15),(.8,8.09,.42),(.73,7.57,.5),(.85,7.95,.3),(.72,7.85,.55),(.73,8.3,.4),(.71,8.6,.4),(.55,8.9,.45),(.6,8.4,1.1),(.6,8.4,-.1),(.6,7.4,.7),(.47,7.1,.85),(.3,6.95,1.1),(.55,6.95,.3),(.6,6.7,.2)]
c1=[(0,56,0),(0,62,16),(0,75,21),(0,82.5,23),(0,86,22),(0,94.5,26),(0,97,23.5),(0,99.5,24),(0,101,22.5),(0,103,23.5),(0,108.5,21.5),(0,111.5,17),(0,112,10),(0,112,7),(0,124,3),(0,75,-21),(0,90,-19),(0,97,-17.5),(0,106,-17),(7.3,85.5,19),(11.3,85.5,16),(3.7,86,20),(8,82.3,20.5),(4.2,95.5,21.5),(6.5,101,19),(14,92,12),(18,82,0),(16.5,95,-1),(18.5,88,-4),(16.5,88,3),(17,75,0),(15.5,64,0),(12,60,0),(14,74,13),(14,74,-13),(14.2,102,7),(11.5,107,11),(7,111,15.5),(12,108,-2),(12.5,122,-3)]
s_,d_=[],[]
for a,b in zip(c0,c1):
    s_.append(a);d_.append(b)
    if a[0]:s_.append((-a[0],a[1],a[2]));d_.append((-b[0],b[1],b[2]))
kafa.W=RBFInterpolator(np.array(s_,float),np.array(d_,float),kernel='thin_plate_spline',smoothing=.0005)
Ph,Nh,Th,O,Ms,UVh=kafa.head();k=~((Ph[Th][:,:,1]<74).all(1)|(Ph[Th][:,:,1]>121).any(1));Th=Th[k]
P=np.stack([-Ph[:,0]*.465,(Ph[:,2]-10)*.45,hz(Ph[:,1])],1);bk=np.clip((Ph[:,1]-109)/6,0,1);P[:,0]*=1-.25*bk;P[:,1]=(P[:,1]+6)*(1-.25*bk)-6;N=np.stack([-Nh[:,0],Nh[:,2],-Nh[:,1]],1)
# yüz düz izdüşümle (önden/yandan) silindir dokuya
az=np.arctan2(Ph[:,0],Ph[:,2]+2);uv=np.stack([(az+np.pi)/2/np.pi,(Ph[:,1]-72)/50],1);uv[:,0]=np.clip(uv[:,0],0,1)
# yüz bölgesine çok çözünürlük: önü genişlet
wu=lambda u:.5+np.sign(u-.5)*np.abs((u-.5)*2)**.62*.5
uv[:,0]=wu(uv[:,0]);w=[]
for o,r in zip(O,Ph[:,1]):k=np.clip((7.25-o[1])/.35,0,1)*np.clip((.95-o[2])/.3,0,1);w.append({'Head':1-k,'Neck':k})

sp=np.ptp(uv[Th][:,:,0],axis=1)>=.4;ek=np.unique(Th[sp]);ek=ek[uv[ek,0]<.5];yn={a:len(uv)+i for i,a in enumerate(ek)};uv=np.vstack([uv,np.stack([np.full(len(ek),.997),uv[ek,1]],1)])
P=np.vstack([P,P[ek]]);N=np.vstack([N,N[ek]]);Ph=np.vstack([Ph,Ph[ek]]);Ms=np.vstack([Ms,Ms[ek]]);w=w+[w[a] for a in ek];Th=Th.copy();Tk=Th[sp];Th[sp]=np.vectorize(lambda a:yn.get(a,a))(Tk)
add(P,outward(P,Th,P*0+[0,-3,167]),uv,w,'kafa',N)
x,y,wx,hh=R['kafa'];q=np.stack([1.5+uv[:,0]*(wx-3),1.5+uv[:,1]*(hh-3),-np.hypot(Ph[:,0],Ph[:,2])*-1],1);ti,tb,_=raster(q,Th,wx,hh);tm=ti>=0;tp=(Ph[Th[ti]]*tb[...,None]).sum(2)[tm];tn=(Ms[Th[ti]]*tb[...,None]).sum(2)[tm];tn/=np.linalg.norm(tn,axis=1,keepdims=True)
def fill(t,m,it):
    m=m.astype(np.float32)
    for _ in range(it):
        k=cv2.blur(m,(3,3));a=cv2.blur(t*m[...,None],(3,3));n=(m==0)&(k>0);t[n]=a[n]/k[n][:,None];m[n]=1
    return t
def yuz():
    X,r,D=tp.T;rf_=np.interp(r,[74,78,85.5,94.5,101,111,125],[76,79,85,93,99,107.5,118]);n=tn;face=np.clip((D-9)/5,0,1);fx=109.5+X*.974-D*.2
    # ağız mikrofonu sağ/sol yanda çizili: yanaklar için yandan
    wf=np.clip(n[:,2]*.97-n[:,0]*.22,0,1)**2*(1+4*face)+1e-3;ws=np.clip(n[:,0],0,1)**3;wr=np.clip(-n[:,0],0,1)**3;wb=np.clip(-n[:,2],0,1)**3
    c=mix([wf,ws,wr,wb],[samp(np.clip(fx,96.5,127),np.clip(rf_,80,116)),samp(477-D,np.clip(r,82,112)),samp(L_(477-D),np.clip(r,82,112)+2),samp(665-X,np.clip(r,93,99))]);t=np.zeros((300,300,3),np.float32);t[tm]=c;return fill(t,tm,16)
# --- eldivenli eller ---
el0=len(V3);a_=KOD.index("RJ=json.load");b_=KOD.index("# --- birle");hs=KOD[a_:b_].replace("DD+","kafa.D+").replace("open(D+","open(kafa.D+");V=kafa.V;VT=kafa.VT;F=kafa.F;FT=kafa.FT;G=kafa.G
R['el']=(0,790,200,234);sv=atlas.copy();SKINHOOK=1
hs=hs.replace("sk1=np.median(IMG[312:330,42:58].reshape(-1,3),0)","sk1=np.array([120.,120,120])")
exec(hs);HANDB=atlas[790:1024,0:200].copy()/120. # gölgeleme katsayısı
HP=list(V3[el0:]);HW=list(W3[el0:]);HU=list(U3[el0:]);HT=list(I3[el0:])
def el():
    skin=np.median(kafa.IMG[222:234,163:178].reshape(-1,3),0);gl=np.array([33.,34,35]);t=np.zeros((234,200,3),np.float32);m=np.zeros((234,200),bool);base=0
    for Pp,Ww,Uu,Tt in zip(HP,HW,HU,HT):
        T=Tt-Tt.min();k=np.array([sum(v for b,v in w.items() if re.search('(Index|Middle|Ring|Pinky)[23]|Thumb3',b)) for w in Ww]);q=np.stack([Uu[:,0]*1024,Uu[:,1]*1024-790,0*Uu[:,0]],1);i,b,_=raster(q,T,200,234);mm=i>=0;kk=np.clip(((k[T[i]]*b).sum(2)-.45)*8,0,1);c=gl*(1-kk[...,None])+skin*kk[...,None];t[mm]=c[mm];m|=mm
    return fill(t,m,8)*np.clip(HANDB,.45,1.25)
# --- birleştir ---
import fast_simplification as fs;from scipy.spatial import cKDTree
tb0=0;bas=np.cumsum([0]+[len(a) for a in V3])
for h in range(2): # eller telefonda hafif olsun
    j=el0+h;Pp=V3[j];T=I3[j]-bas[j];q,inv=np.unique(np.round(Pp,3),axis=0,return_inverse=True);Tq=inv.ravel()[T];Tq=Tq[(Tq[:,0]!=Tq[:,1])&(Tq[:,1]!=Tq[:,2])&(Tq[:,0]!=Tq[:,2])]
    vo,fo_=fs.simplify(q.astype(np.float32),Tq.astype(np.int32),.72);nn_=cKDTree(Pp).query(vo)[1]
    V3[j]=vo.astype(float);U3[j]=U3[j][nn_];N3[j]=N3[j][nn_];W3[j]=[W3[j][a] for a in nn_];I3[j]=fo_
ob=np.cumsum([0]+[len(a) for a in V3]);
for j in range(len(I3)):I3[j]=(I3[j] if j in(el0,el0+1) else I3[j]-bas[j])+ob[j]
nv=int(ob[-1])
V3=np.vstack(V3);U3=np.vstack(U3);N3=np.vstack(N3);I3=np.vstack(I3);W3=sum(W3,[])
a=V3[I3];ar=np.linalg.norm(np.cross(a[:,1]-a[:,0],a[:,2]-a[:,0]),axis=1);I3=I3[ar>1e-4]
for ad,im0 in(('alderon',AL),('siberia',SB)):
    kafa.IMG=im0;atlas[:]=0
    for rg,f in JOBS:paint(rg,f)
    atlas[330:630,0:300]=yuz();atlas[790:1024,0:200]=el();paint('siyah',JOBS[[j[0] for j in JOBS].index('siyah')][1])
    im=np.clip(atlas,0,255);bl=cv2.GaussianBlur(im,(0,0),2.2);im=np.clip(im+(im-bl)*.45,0,255)/255;im=np.clip(im**.9*255,0,255).astype(np.uint8);cv2.imwrite(f'{ad}.png',im);cv2.imwrite(f'{ad}.webp',im,[cv2.IMWRITE_WEBP_QUALITY,88])
print('parça',[len(t) for t in (HT[0],HT[1],Th)]);cs=KOD[KOD.index("si=np.zeros((nv,4)"):];cs=cs.replace(cs[cs.index("# koyu"):cs.index("sw8=")],"").replace("kisi.bin","asker2.bin").replace("kisi.npz","asker2.npz");exec(cs)
