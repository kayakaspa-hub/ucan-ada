import numpy as np,os
D='/home/claude/mh/makehuman/data/'
def load():
    V=[];VT=[];F=[];FT=[];G=[];g=''
    for l in open(D+'3dobjs/base.obj'):
        p=l.split()
        if not p:continue
        if p[0]=='v':V.append([float(x) for x in p[1:4]])
        elif p[0]=='vt':VT.append([float(x) for x in p[1:3]])
        elif p[0]=='g':g=p[1]
        elif p[0]=='f':
            q=[x.split('/') for x in p[1:]];F.append([int(x[0])-1 for x in q]);FT.append([int(x[1])-1 for x in q]);G.append(g)
    return np.array(V),np.array(VT),np.array(F),np.array(FT),np.array(G)
def target(V,name,w):
    n=0
    for l in open(D+'targets/'+name+'.target'):
        if l[0]=='#':continue
        p=l.split()
        if len(p)==4:V[int(p[0])]+=w*np.array([float(x) for x in p[1:]]);n+=1
def man():
    V,VT,F,FT,G=load()
    for a,w in(('young',.45),('old',.55)):
        target(V,f'macrodetails/universal-male-{a}-averagemuscle-averageweight',w);target(V,f'macrodetails/caucasian-male-{a}',w)
    return V,VT,F,FT,G
