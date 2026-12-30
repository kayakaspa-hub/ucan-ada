import numpy as np,subprocess
from scipy.signal import lfilter,butter,sosfilt,iirpeak,spectrogram
from scipy.io import wavfile
F=44100;R=np.random.default_rng(5)
def bp(x,a,b,n=2):return sosfilt(butter(n,[a,b],'band',fs=F,output='sos'),x)
def lp(x,a,n=2):return sosfilt(butter(n,a,'low',fs=F,output='sos'),x)
def hp(x,a,n=2):return sosfilt(butter(n,a,'high',fs=F,output='sos'),x)
def tepe(x,f,q,g):
    b,a=iirpeak(f,q,fs=F);return x+(g-1)*lfilter(b,a,x)
D=13.;N=int(D*F);t=np.arange(N)/F
# senaryo: rölanti → gaz, 3 vites → sabit hız → gaz kesme → rölanti  (devir 0..1, yük 0..1, hız 0..1)
P=[(0,.0,.12,0),(2.2,.0,.12,0),(2.35,.06,1,0),(4.0,.82,1,.25),(4.18,.42,.15,.27),(4.35,.44,1,.28),(6.2,.86,1,.55),(6.4,.5,.15,.57),(6.55,.52,1,.58),(8.4,.8,1,.88),(8.8,.68,.45,.9),(10.4,.68,.45,.9),(10.6,.64,.02,.88),(12.1,.1,.02,.2),(12.5,.0,.12,.0),(13,.0,.12,0)]
P=np.array(P);it=lambda k:lp(np.pad(np.interp(t,P[:,0],P[:,k]),(4000,0),'edge'),9,1)[4000:]
rev,yuk,hiz=it(1),np.clip(it(2),0,1),np.clip(it(3),0,1)
def atesle(freq,cyl,jit=.012):
    """her ateşlemede bir basınç vuruşu; silindirler birbirinden biraz farklı"""
    ph=np.cumsum(freq)/F;k=np.flatnonzero(np.diff(np.floor(ph))>0);x=np.zeros(N);dalga=1+.03*lfilter([.002],[1,-.998],R.normal(size=N))*8
    for i,j in enumerate(k):
        j=int(j+R.normal()*jit*F/freq[j])
        if 0<=j<N:x[j]+=cyl[i%len(cyl)]*(1+R.normal()*.07)
    return x
def cekirdek(ms,neg):
    n=int(F*.012);u=np.arange(n)/F*1000;return np.where(u<ms,np.sin(np.pi*u/ms)**1.5,0)-neg*np.where((u>ms)&(u<ms*3.2),np.sin(np.pi*(u-ms)/(ms*2.2)),0)
def boru(x,ms,g,ton):
    d=int(ms*F/1000);a=np.zeros(d+3);a[0]=1;a[d]=g*(1-ton)/2;a[d+1]=g*ton+ .0;a[d+2]=g*(1-ton)/2;return lfilter([1],a,x)
def egzoz(x,borular,kesim):
    y=sum(boru(x,m,g,.5) for m,g in borular)/len(borular);return lp(y,kesim)
def yol():
    n=R.normal(size=N);return (bp(n,90,420,1)*.9+bp(n,500,1500,1)*.25)*hiz**1.3
def son(x,ad,tavan=.8):
    x=hp(x,55);x/=np.percentile(abs(x),99.5);x=np.tanh(x*.95);x*=tavan/abs(x).max();f=np.minimum(1,np.minimum(t/.25,(D-t)/.5));x*=f
    wavfile.write(ad+'.wav',F,(x*32767).astype(np.int16));subprocess.run(['ffmpeg','-y','-loglevel','error','-i',ad+'.wav','-b:a','160k',ad+'.mp3'],check=True)
    S=np.abs(np.fft.rfft(x))**2;fr=np.fft.rfftfreq(N,1/F);T=S.sum();print(ad,'<150: %.0f%%  150-1000: %.0f%%  1-3k: %.0f%%  >3k: %.1f%%'%tuple(100*S[(fr>=a)&(fr<b)].sum()/T for a,b in[(0,150),(150,1000),(1000,3000),(3000,22050)]));return x
# 1) V8 benzinli arazi aracı: tok, yuvarlak homurtu
f=(760+rev*2900)/60*4;x=atesle(f,[1,.82,.95,.74,1.05,.8,.9,.86]);a=lfilter(cekirdek(3.0,.45),[1],x);b=lfilter(cekirdek(1.5,.5),[1],x);e=a*(1-.55*yuk)+b*(.25+.95*yuk)
g=lfilter([.012],[1,-.988],x)*4;gaz=bp(R.normal(size=N),250,1500,1)*g*(.05+.3*yuk)
y=egzoz(e+gaz,[(6.3,.52),(8.1,.46),(4.4,.3)],1500);y=tepe(tepe(tepe(y,140,1.6,1.7),290,1.8,2.1),560,2,1.7);y*=(.5+.6*yuk)*(1+.25*rev);v8=y/np.std(y)+yol()*2.3;v8=son(v8,'1-v8-tok')
# 2) dizel zırhlı: kalın, takırtılı, hafif türbo
f=(680+rev*1750)/60*3;x=atesle(f,[1,.9,1.04,.86,.97,.92],.008);e=lfilter(cekirdek(2.6,.4),[1],x)*(.6+.6*yuk)
nt=lfilter(np.exp(-np.arange(400)/F/.0022),[1],x)*R.normal(size=N);tik=bp(nt,900,2300,1)*(.34-.12*yuk);g=lfilter([.012],[1,-.988],x)*4;gaz=bp(R.normal(size=N),200,1100,1)*g*(.05+.28*yuk)
y=egzoz(e+gaz,[(7.4,.5),(5.6,.42)],1250)+tik;y=hp(tepe(tepe(y,260,1.5,2.6),480,1.8,2.6),150,1);tb=np.cumsum(1500+1700*lp(np.pad(rev*yuk,(4000,0)),1.2,1)[4000:])/F;tur=np.sin(2*np.pi*tb)*lp(rev*yuk,1.5,1)*.06
y=y/np.std(y)*(.62+.45*yuk)+tur+yol()*2.1;son(y,'2-dizel-zirhli')
# 3) elektrikli: yumuşak uğultu
sp=hiz+rev*.12;f0=85+sp*235;ph=2*np.pi*np.cumsum(f0)/F;y=np.zeros(N)
for m,gk in[(1,1),(1.5,.55),(2,.5),(3,.22),(4,.1)]:
    for dt in(-.004,.0035):y+=gk*np.sin(ph*m*(1+dt)+m)
y*=(.35+.65*yuk)*(.25+.75*np.clip(sp*2.2,0,1));y=tepe(lp(y,1300),320,1.2,1.5);y=y+yol()*3.2+lp(R.normal(size=N),160)*.5*(.2+hiz);son(y,'3-elektrikli',.7)
import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as pl
fg,ax=pl.subplots(3,1,figsize=(11,9))
for q,n in zip(ax,['1-v8-tok','2-dizel-zirhli','3-elektrikli']):
    _,s=wavfile.read(n+'.wav');q.specgram(s/32768.,NFFT=4096,Fs=F,noverlap=3000,vmin=-120,vmax=-40);q.set_ylim(0,3000);q.set_title(n)
pl.tight_layout();pl.savefig('spek.png',dpi=70)
