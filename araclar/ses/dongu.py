# V8 döngüleri: 5 devir × 2 yük (gazsız, gazlı). Her parça kendini tekrar eder, iki yanında pay vardır.
import re,json,subprocess,numpy as np
src=open('motor.py').read();exec(src[:src.index("D=13.")])
exec(src[src.index("def cekirdek"):src.index("def yol")].replace("def egzoz","def egzoz"))
from scipy.io import wavfile
PAY=int(.12*F);out=[];tab=[];top=0
for rev in(0,.22,.45,.7,1.0):
  f=(760+rev*2900)/60*4;tur=max(1,round(1.5*f/8));L=round(tur*8/f*F)
  for yuk in(0,1):
    r=np.random.default_rng(int(rev*100)+yuk);n=tur*8;x1=np.zeros(L);cyl=[1,.82,.95,.74,1.05,.8,.9,.86]
    for i in range(n):
        j=int((i/f+r.normal()*.012/f)*F)%L;x1[j]+=cyl[i%8]*(1+r.normal()*.07)
    nz=r.normal(size=L);N=L*4;x=np.tile(x1,4);nz=np.tile(nz,4)
    y0=.12 if rev==0 and not yuk else yuk
    a=lfilter(cekirdek(3.0,.45),[1],x);b=lfilter(cekirdek(1.5,.5),[1],x);e=a*(1-.55*y0)+b*(.25+.95*y0)
    g=lfilter([.012],[1,-.988],x)*4;gaz=bp(nz,250,1500,1)*g*(.05+.3*y0)
    y=egzoz(e+gaz,[(6.3,.52),(8.1,.46),(4.4,.3)],1500);y=tepe(tepe(tepe(y,140,1.6,1.7),290,1.8,2.1),560,2,1.7)
    y=hp(y,55);y=y/np.std(y[2*L:3*L])*(.5+.6*y0)*(1+.25*rev);y=np.tanh(y*.42)*.8
    s=y[2*L-PAY:3*L+PAY];tab.append([round(rev,2),yuk,round((top+PAY*.5)/F,5),round(L/F,6)]);out.append(s);top+=len(s)
s=np.concatenate(out);print(abs(s).max(),len(s)/F);wavfile.write('motor.wav',F,(s*32767).astype(np.int16))
subprocess.run('ffmpeg -y -loglevel error -i motor.wav -ac 1 -b:a 112k -map_metadata -1 /home/claude/carkci/ucan-ada/motor.mp3',shell=True,check=True);print(json.dumps(tab))
