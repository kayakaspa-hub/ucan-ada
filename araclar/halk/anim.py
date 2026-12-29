# asker.glb içindeki Idle/Walk/Run kliplerini MakeHuman iskeletine aktarır (dünya eksenlerinde dönüş farkı)
import json,struct,numpy as np
from scipy.spatial.transform import Rotation as Ro,Slerp
g=open('/home/claude/test/asker.glb','rb').read();n=struct.unpack('<I',g[12:16])[0];J=json.loads(g[20:20+n])
def acc(i):
    a=J['accessors'][i];bv=J['bufferViews'][a['bufferView']];off=20+n+8+bv.get('byteOffset',0)+a.get('byteOffset',0);c={'SCALAR':1,'VEC3':3,'VEC4':4}[a['type']];t={5126:'<f4',5122:'<i2',5120:'i1'}[a['componentType']]
    d=np.frombuffer(g,t,a['count']*c,off).reshape(-1,c).astype(float);return d/{'<f4':1,'<i2':32767,'i1':127}[t]
N=J['nodes'];par={c:i for i,q in enumerate(N) for c in q.get('children',[])};ad={i:q['name'].replace('mixamorig:','').replace('mixamorig','') for i,q in enumerate(N)}
clip={a['name']:a for a in J['animations']}
def dunya(name,t):
    a=clip[name];ch={}
    for c in a['channels']:
        s=a['samplers'][c['sampler']];ch[(c['target']['node'],c['target']['path'])]=s
    R={};P={}
    def deger(i,path):
        s=ch.get((i,path));q=N[i].get(path,{'rotation':[0,0,0,1],'translation':[0,0,0]}[path])
        if not s:return np.array(q,float)
        T=acc(s['input'])[:,0];V=acc(s['output']);tt=min(max(t,T[0]),T[-1])
        if len(T)<2:return V[0]
        if path=='rotation':return Slerp(T,Ro.from_quat(V))([tt]).as_quat()[0]
        return np.array([np.interp(tt,T,V[:,k]) for k in range(3)])
    def go(i):
        if i in R:return
        r=Ro.from_quat(deger(i,'rotation'));p=deger(i,'translation');sc=.01 if ad[i]!='Character' else 1
        if i in par:go(par[i]);R[i]=R[par[i]]*r;P[i]=P[par[i]]+R[par[i]].apply(p*.01)
        else:R[i]=r;P[i]=p
    for i in range(len(N)):go(i)
    Y=Ro.from_euler('y',180,degrees=True)
    return {ad[i]:Y*R[i] for i in R},{ad[i]:Y.apply(P[i]) for i in P}
def sure(name):return max(acc(s['input'])[-1,0] for s in clip[name]['samplers'])
RT,PT=dunya('TPose',0)
