import cv2,numpy as np
def ikon(ad,cik,ok=0):
    a=cv2.imread(f'ham-{ad}.png',-1).astype(np.float32)[:,::-1];al=a[:,:,3]/255;l=cv2.cvtColor(a[:,:,:3].astype(np.uint8),cv2.COLOR_BGR2GRAY).astype(np.float32)
    b=cv2.GaussianBlur(l*al,(0,0),2.2)/np.maximum(cv2.GaussianBlur(al,(0,0),2.2),.02);t=np.clip((b-22)/95,0,1);v=128+127*t**.55
    # parçaların ayrılması için iç kenarlar koyulaşır
    e=np.abs(b-cv2.GaussianBlur(b*al,(0,0),9)/np.maximum(cv2.GaussianBlur(al,(0,0),9),.02));v=np.clip(v-np.clip(b*0+ (cv2.GaussianBlur(b,(0,0),9)-b),0,60)*.7,105,255)
    ys,xs=np.where(al>.3);y0,y1,x0,x1=ys.min(),ys.max(),xs.min(),xs.max();s=max(y1-y0,x1-x0)+24;cx,cy=(x0+x1)//2,(y0+y1)//2
    o=np.zeros((s,s,4),np.float32);px=np.pad(np.dstack([v,v,v,al*255]),((s,s),(s,s),(0,0)));o=px[cy+s-s//2:cy+s-s//2+s,cx+s-s//2:cx+s-s//2+s]
    # saydamlıkla çarpılı küçültme
    A=o[:,:,3:]/255;k=cv2.resize(np.dstack([o[:,:,:3]*A,o[:,:,3]]),(160,160),interpolation=cv2.INTER_AREA);A=np.maximum(k[:,:,3:]/255,1e-3);cv2.imwrite(cik,np.dstack([k[:,:,:3]/A,k[:,:,3]]).clip(0,255).astype(np.uint8))
for a,c in(('comel','ik-comel.png'),('nisan','ik-ayak.png'),('atla0','ik-z0.png'),('atla1','ik-z1.png'),('atla2','ik-z2.png'),('yuru3','ik-yuru.png'),('kos1','ik-kos.png'),('yuru0','ik-hizli.png')):ikon(a,c)
F=['ik-comel.png','ik-ayak.png','ik-z0.png','ik-z1.png','ik-z2.png','ik-yuru.png','ik-hizli.png','ik-kos.png'];R=[]
for s in(160,48):
    r=[]
    for f in F:
        a=cv2.resize(cv2.imread(f,-1).astype(float),(s,s),interpolation=cv2.INTER_AREA);al=a[:,:,3:]/255;i=a[:,:,:3]*al+45*(1-al);i=cv2.copyMakeBorder(i.astype(np.uint8),6,6,(172-s)//2,(172-s)//2,0,value=(45,45,45));r.append(i)
    R.append(np.hstack(r))
cv2.imwrite('ikonlar.png',np.vstack(R))
