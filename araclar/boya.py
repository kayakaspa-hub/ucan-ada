import re
src=open('uret.py').read();exec(src[:src.index("axis=lambda")]);exec(src[src.index("axis=lambda"):src.index("# kıyı uzaklığı")])
import struct
D=np.load('arazi.npz');h=D['h'];SM_=D['smask'];used=np.maximum(D['used'],SM_>.4);inl=D['inl'];buz=D['buz'];town=D['town'];J=json.load(open('yol.json'));ob=J['ob'];WL=-1.1
K=1.5;W_,H_=int((NX-1)*GS*K),int((NZ-1)*GS*K)
px=(np.arange(W_)+.5)/K+X0;pz=(np.arange(H_)+.5)/K+Z0;PX,PZ=np.meshgrid(px,pz)
def up(a,o=1):return cv2.remap(a.astype(np.float32),((PX-X0)/GS).astype(np.float32),((PZ-Z0)/GS).astype(np.float32),cv2.INTER_CUBIC if o>1 else cv2.INTER_LINEAR)
hh=up(h,3);gx,gz=np.gradient(h,GS)[::-1];sl=np.hypot(gx,gz);S=up(sl)
def F(s,seed,o=4):return up(fbm(X,Z,s,seed,o))
# iklim: kar sınırı güneyde (Siberia) yerde, kuzeyde (Alderon) dağın üstünde. Aynı formül oyunda da var
line=lambda z:-40+290*(lambda t:t*t*(3-2*t))(np.clip((z+330)/660,0,1))
pn=lambda x,z:np.sin(x*.083+1.3)*np.sin(z*.071)+.6*np.sin(x*.19+z*.13)+.4*np.sin(z*.31-x*.23)
snow=lambda x,h_,z:sm(-16,16,h_-line(z)+pn(x,z)*9)
KAR=snow(PX,hh,PZ)*sm(.4,2.2,hh)
sonb=sm(-120,190,PZ) # sonbahar etkisi
n1,n2,n3=F(70,201),F(28,211),F(150,221);C=lambda *c:np.array(c,float)
def mixc(a,b,t):return a+(b-a)*np.clip(t,0,1)[...,None]
gA=mixc(mixc(np.broadcast_to(C(118,112,58),PX.shape+(3,)),C(164,142,80),.5+n1*1.6),C(98,104,50),.25+n2*1.6)
gM=mixc(np.broadcast_to(C(88,100,54),PX.shape+(3,)),C(116,112,70),.5+n1*1.5)
c=mixc(gM,gA,sonb)
# orman sıklığı: ağaç yerleri de bunu kullanır
fd=sm(-.1,.35,fbm(X,Z,140,231,3)+.12)*sm(6,26,inl)*(1-town)*sm(.95,.6,sl)*sm(175,95,h);gol=sm(ob['gol'][2]+14,ob['gol'][2]+34,np.hypot(X-ob['gol'][0],Z-ob['gol'][1]))*sm(ob['buz'][2]+8,ob['buz'][2]+26,np.hypot(X-ob['buz'][0],Z-ob['buz'][1]));fd=fd*gol
FD=up(fd);yap=np.clip(FD*1.1+n2*.7,0,1)*sonb;c=mixc(c,C(158,92,38),yap*.75);c=mixc(c,C(122,58,30),yap*np.clip(n1*2,0,1)*.6);c=mixc(c,C(70,74,42),FD*(1-sonb)*.6)
c=mixc(c,C(146,132,104),sm(60,120,hh)*.55);kaya=np.clip(sm(.75,1.15,S+n2*.35),0,1);c=mixc(c,mixc(np.broadcast_to(C(112,104,94),PX.shape+(3,)),C(142,134,122),.5+n2*1.5),kaya)
c=mixc(c,C(190,170,126),sm(WL+2.4,WL+.9,hh+n2*1.2)*(1-kaya));
rng2=np.random.default_rng(4);benek=cv2.GaussianBlur(rng2.random(PX.shape).astype(np.float32),(0,0),.8)
# yollar
rd=np.zeros(PX.shape,np.float32);tr=np.zeros(PX.shape,np.float32)
for y in J['yol']:
    q=np.array(y['p']);pts=np.stack([(q[:,0]-X0)*K,(q[:,1]-Z0)*K],1);im=np.zeros(PX.shape,np.uint8);cv2.polylines(im,[np.round(pts*16).astype(np.int32)],False,255,max(2,round((y['w']-.8)*K)),cv2.LINE_AA,4);im=cv2.GaussianBlur(im,(0,0),1.5).astype(np.float32)/255
    (rd if y['w']>4.5 else tr)[...]=np.maximum(rd if y['w']>4.5 else tr,im)
sm2=up(SM_);yolm=np.clip(np.maximum(rd,tr)*(1.12+(benek-.5)*2.2)+sm(.3,.8,sm2)*.7,0,1)
rd=np.maximum(rd,0);yc=mixc(np.broadcast_to(C(142,114,78),PX.shape+(3,)),C(166,140,102),benek*2-.5);yc=mixc(yc,C(150,140,124),sm(60,110,hh));yc=mixc(yc,C(176,92,36),(benek>.6)*sonb*.8)
kk=KAR*(1-kaya*.62)*np.clip(1-sm(.95,1.7,S),0.12,1)
sc=mixc(np.broadcast_to(C(226,232,241),PX.shape+(3,)),C(205,214,228),.5+n2*1.4);c=mixc(c,sc,kk);ys=mixc(np.broadcast_to(C(186,189,196),PX.shape+(3,)),C(150,142,134),.35+n1);yc=mixc(yc,ys,KAR*.9);c=mixc(c,yc,yolm*.93)
b=up(buz.astype(float));bc=mixc(np.broadcast_to(C(150,182,200),PX.shape+(3,)),C(206,222,232),.5+n2*2);c=mixc(c,bc,sm(.3,.7,b))
c=mixc(c,C(132,122,94),sm(WL-.1,WL-.8,hh));c=mixc(c,C(66,86,82),sm(WL-.8,WL-2.6,hh));c=mixc(c,C(43,92,110),sm(-4,-6.5,hh))
# yumuşak çevre gölgesi ve büyük ölçekli güneş gölgesi
ao=np.clip(1-(gaussian_filter(h,5)-h)*.028,.62,1.1);sd=np.array([20,35,10.])/35;hs=h.copy();sh=np.ones_like(h)
for k in range(1,34):
    st_=k*GS*1.6;q=map_coordinates(h,[(Z+sd[2]*st_-Z0)/GS,(X+sd[0]*st_-X0)/GS],order=1,mode='nearest');sh=np.minimum(sh,np.clip(1-(q-h-st_)/5,0,1))
sh=gaussian_filter(sh,.8);c=c*(up(ao)*(.66+.34*up(sh)))[...,None]*(.93+.14*benek)[...,None]
c=np.clip(c,0,255);cv2.imwrite('zemin.webp',c[:,:,::-1].astype(np.uint8),[cv2.IMWRITE_WEBP_QUALITY,90]);cv2.imwrite('b.png',cv2.resize(cv2.rotate(c[:,:,::-1].astype(np.uint8),cv2.ROTATE_90_CLOCKWISE),None,fx=.55,fy=.55,interpolation=cv2.INTER_AREA))
# --- ağaçlar --- tür: 0-3 iğne yapraklı, 4-6 sonbahar geniş yapraklı
yd=(distance_transform_edt(used<.5))*GS
def at(a,x,z):return map_coordinates(a,[[(z-Z0)/GS],[(x-X0)/GS]],order=1)[0]
hucre={};AG=[]
def bos(x,z,g):
    k=(int(x//8),int(z//8))
    return all(np.hypot(x-a,z-b)>=g for i in(-1,0,1) for j in(-1,0,1) for a,b in hucre.get((k[0]+i,k[1]+j),()))
r3=np.random.default_rng(21);t0=0
while len(AG)<7200 and t0<260000:
    t0+=1;x=r3.uniform(X0+30,-X0-30);z=r3.uniform(Z0+20,-Z0-20);y=at(h,x,z)
    if y<WL+1.2 or at(sl,x,z)>.95 or at(yd,x,z)<4.5:continue
    f=at(fd,x,z);tw=at(town,x,z);k=.05*(1-tw)*(y<150)*at(gol,x,z)+f*.95
    if tw>.4:k=.16*(at(SM_,x,z)<.05)*(at(yd,x,z)>3.4)*(abs(z)<868)
    if r3.random()>k or not bos(x,z,4.2 if f>.5 else 7):continue
    s=float(snow(x,y,z));sn=float(sm(-120,190,z));igne=np.clip(s*1.3+ (y-70)/70+ .55*(1-sn)+.1,0,1)
    if r3.random()<igne:tur=r3.choice(4,p=[.4,.3,.08,.22] if s>.3 else [.3,.2,.38,.12])
    else:tur=4+r3.choice(3,p=[.42,.33,.25])
    ol=r3.uniform(.8,1.45)*(1-.35*sm(80,150,y));hucre.setdefault((int(x//8),int(z//8)),[]).append((x,z));AG.append((x,z,tur,ol,r3.random(),r3.random()))
print('ağaç',len(AG),np.bincount([a[2] for a in AG]))
KY=[];t0=0
while len(KY)<560 and t0<200000:
    t0+=1;x=r3.uniform(X0+30,-X0-30);z=r3.uniform(Z0+20,-Z0-20);y=at(h,x,z)
    if y<WL-.3 or at(yd,x,z)<6.5 or at(town,x,z)>.3:continue
    if r3.random()>(.05+.6*sm(40,120,y)+.5*sm(.7,1.1,at(sl,x,z))*(y>10)) or not bos(x,z,7):continue
    hucre.setdefault((int(x//8),int(z//8)),[]).append((x,z));KY.append((x,z,r3.integers(3),r3.choice([.8,1.2,1.9,3.],p=[.35,.35,.2,.1])*r3.uniform(.8,1.2),r3.random(),r3.random()))
print('kaya',len(KY))
def pak(l,o):
    a=np.array(l);x=np.round((a[:,0]-X0)*50).astype('<u2');z=np.round((a[:,1]-Z0)*34).astype('<u2');return x.tobytes()+z.tobytes()+a[:,2].astype('u1').tobytes()+np.round(a[:,3]*o).astype('u1').tobytes()+np.round(a[:,4]*255).astype('u1').tobytes()+np.round(a[:,5]*255).astype('u1').tobytes()
hd=json.dumps(dict(nx=NX,nz=NZ,gs=GS,x0=X0,z0=Z0,ag=len(AG),ky=len(KY),ob=ob,seh=J['seh'],yol=[dict(ad=y['ad'],w=y['w'],p=[[round(a,1) for a in q] for q in y['p']+[y['p'][-1]]]) for y in J['yol']]),separators=(',',':')).encode();hd+=b' '*(-(len(hd)+4)%4)
yo=np.clip(yd*8,0,255).astype('u1')
b=struct.pack('<I',len(hd))+hd+np.round((h+20)*200).astype('<u2').tobytes()+pak(AG,100)+pak(KY,60)+yo.tobytes();open('dunya.bin','wb').write(b);print(len(b))
