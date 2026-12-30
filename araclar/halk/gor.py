import sys,struct,json,numpy as np,cv2
sys.path.insert(0,'/home/claude/ucan-ada/araclar')
import ras
def oku(f):
    b=open(f,'rb').read();n=struct.unpack('<I',b[:4])[0];h=json.loads(b[4:4+n]);at=[4+n];o=[]
    def al(t,m):
        a=np.frombuffer(b,t,m,at[0]);at[0]+=-(-a.nbytes//4)*4;return a
    for q in h['m']:
        v=q['v'];o.append(dict(P=al('<u2',v*3).reshape(-1,3)*q['s']+q['lo'],nb=al('i1',v*4).reshape(-1,4),cb=al('u1',v*4).reshape(-1,4),ix=al('u1',v*4).reshape(-1,4),w=al('u1',v*4).reshape(-1,4),near=al('<u2',q['i']).reshape(-1,3),far=al('<u2',q['f']).reshape(-1,3),K=al('<i2',q['kare']*20*12).reshape(q['kare'],20,3,4)))
    return h,o
def ciz(m,kare,yaw,A,B,S=620,far=0,pal=(.45,.3,.75)):
    K=m['K'][kare]/np.where(np.arange(4)==3,8000,30000);w=m['w']/255.;Q=np.zeros_like(m['P']);N=np.zeros_like(Q);n0=m['nb'][:,:3]/127
    for k in range(4):
        M=K[m['ix'][:,k]];Q+=w[:,k:k+1]*(np.einsum('nij,nj->ni',M[:,:,:3],m['P'])+M[:,:,3]);N+=w[:,k:k+1]*np.einsum('nij,nj->ni',M[:,:,:3],n0)
    c,s=np.cos(yaw),np.sin(yaw);R=np.array([[c,0,s],[0,1,0],[-s,0,c]]);Q=Q@R.T;N=N@R.T;W=int(S*.62);k=(S-20)/2.9
    P=np.stack([W/2+Q[:,0]*k,S-10-Q[:,1]*k,Q[:,2]],1);T=m['far'] if far else m['near'];tid,bc,_=ras.raster(P,T,W,S)
    r=m['nb'][:,3];C=m['cb'][:,:3]/127.;C=C*np.where(r[:,None]==1,A,np.where(r[:,None]==2,B,np.where(r[:,None]==3,pal,1.)));C=C*(.45+.6*np.clip(N@np.array([.4,.6,.7]),0,1))[:,None]
    im=np.full((S,W,3),.75);q=tid>=0;im[q]=np.einsum('pk,pkc->pc',bc[q],C[T[tid[q]]]);return (np.clip(im,0,1)**(1/1.6)*255).astype(np.uint8)[:,:,::-1]
if __name__=='__main__':
    h,o=oku('/home/claude/carkci/ucan-ada/halk.bin')
    cv2.imwrite('/tmp/s.png',np.hstack([ciz(m,k,y,(.35,.3,.22),(.15,.15,.18)) for m in o for k,y in((44,.4),)]+[ciz(o[0],44,3.4,(.35,.3,.22),(.15,.15,.18))]))
    for m in o:
        q=(m['ix'][:,0]==5)&(m['w'][:,0]>200);print(m['P'][q].min(0).round(3),m['P'][q].max(0).round(3))
