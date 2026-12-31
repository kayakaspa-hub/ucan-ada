from PIL import Image,ImageDraw,ImageFont,ImageFilter,ImageEnhance
import numpy as np
D='/home/claude/carkci/urfa-city/';F='/usr/share/fonts/truetype/google-fonts/Poppins-Bold.ttf'
u5=Image.open('u5.png').convert('RGB');u4=Image.open('u4.png').convert('RGB');print(u5.size)
def isit(im):
    a=np.asarray(im).astype(float);h=a.shape[0];g=np.linspace(1,0,h)[:,None,None]
    return Image.fromarray(np.clip(a*[1.06,.95,.82]+g*np.array([34,8,-14]),0,255).astype('uint8'))
# menü arkası: sola doğru koyulaşır
a=np.asarray(isit(u5)).astype(float);h,w,_=a.shape;x=np.linspace(0,1,w)[None,:,None];k=np.clip((x-.0)/.55,0,1)*.62+.0
y=np.linspace(0,1,h)[:,None,None];k=k*(1-.45*np.clip((y-.7)/.3,0,1))
Image.fromarray((a*k+np.array([10,20,32])*(1-k)).astype('uint8')).save(D+'menu-arka.webp',quality=80)
def yazi(d,xy,t,size,anchor='mm',**q):d.text(xy,t,fill=255,font=ImageFont.truetype(F,size),anchor=anchor,**q)
def altin(sz,ciz):
    m=Image.new('L',sz,0);ciz(ImageDraw.Draw(m));ys=np.where(np.asarray(m).max(1)>0)[0];t=np.clip((np.arange(sz[1])-ys[0])/(ys[-1]-ys[0]),0,1)[:,None]
    c=np.array([255,240,200])*(1-t)+np.array([226,158,62])*t;g=np.repeat(c[:,None,:],sz[0],1).astype('uint8');o=Image.fromarray(g).convert('RGBA');o.putalpha(m);return o,m
def kemer(d,cx,ty,s):  # iki kale sütunu ve kemer
    for i in(-1,1):
        X=cx+i*s*.62;d.rectangle((X-s*.13,ty+s*.32,X+s*.13,ty+s*1.5),fill=255);d.rectangle((X-s*.24,ty+s*.12,X+s*.24,ty+s*.3),fill=255);d.rectangle((X-s*.24,ty+s*1.5,X+s*.24,ty+s*1.62),fill=255)
def damga(ciz,sz,gol=8):
    o,m=altin(sz,ciz);g=Image.new('RGBA',sz,(0,0,0,0));g.putalpha(m.filter(ImageFilter.GaussianBlur(gol)).point(lambda v:min(255,int(v*1.5))));z=Image.new('RGBA',sz,(20,10,0,0));z.putalpha(g.getchannel('A'));z.alpha_composite(o);return z
def l1(d):
    kemer(d,320,8,72);yazi(d,(320,190),'URFA',150);yazi(d,(320,278),'C I T Y',44);d.rectangle((60,275,215,281),fill=255);d.rectangle((425,275,580,281),fill=255)
L=damga(l1,(640,310),6);L.save(D+'logo-yazi.webp',quality=88)
# simge
c=isit(u5).crop((560,75,1160,675)).resize((512,512),Image.LANCZOS);c=ImageEnhance.Contrast(c).enhance(1.08)
a=np.asarray(c).astype(float);y=np.linspace(0,1,512)[:,None,None];k=1-.88*np.clip((y-.5)/.3,0,1);c=Image.fromarray((a*k+np.array([12,18,28])*(1-k)).astype('uint8'))
c=c.convert('RGBA')
def l2(d):yazi(d,(256,378),'URFA',128);yazi(d,(256,452),'C I T Y',36)
c.alpha_composite(damga(l2,(512,512),5));c=c.convert('RGB');P=lambda i:i.quantize(200,dither=Image.FLOYDSTEINBERG)
P(c).save(D+'logo-maske-512.png',optimize=True)
q=Image.new('L',(2048,2048),0);ImageDraw.Draw(q).rounded_rectangle((0,0,2047,2047),radius=470,fill=255);q=q.resize((512,512),Image.LANCZOS)
r=c.convert('RGBA');r.putalpha(q);r.save(D+'logo-512.png',optimize=True);r.resize((192,192),Image.LANCZOS).save(D+'logo-192.png',optimize=True);c.resize((180,180),Image.LANCZOS).save(D+'logo-180.png',optimize=True)
isit(u4).crop((60,180,1500,560)).resize((900,238),Image.LANCZOS).save(D+'harita-dunya.webp',quality=80)
