"""Conservative cut following edges from the outer jaw to an open neck ring."""
from collections import defaultdict
import heapq
import numpy as np
from . import core

def key(a,b):
    return (min(a,b),max(a,b))

def smooth_edge_path(p, incident, start, end, other_rim, side, mouth, width_bias):
    a,b=p[start],p[end]
    vec=b-a; length=float(np.linalg.norm(vec))
    if length<.035:raise core.FitError("找不到足够长度的下颌拓扑边")
    adj=defaultdict(list)
    for (i,j),faces in incident.items():
        if len(faces)!=2:continue
        adj[i].append(j);adj[j].append(i)
    ar=np.arange(len(p))
    f=(p-a)@vec/(length*length)
    # A smooth reference arc only scores real edges; it makes no cuts itself.
    dev=np.linalg.norm(p-(a+np.clip(f,0,1)[:,None]*vec),axis=1)
    valid=(p[:,0]*side>max(.025, min(abs(a[0]),abs(b[0]))-.10))&(p[:,1]<mouth+.15)&(dev<max(.11,.53*length))
    valid[list(other_rim)]=False;valid[start]=valid[end]=True
    first=(-1,start); dist={first:0.}; prev={}; todo=[(0.,-1,start)]
    while todo:
        d,i,j=heapq.heappop(todo)
        if d!=dist.get((i,j)):continue
        if j==end:
            state=(i,j); chain=[j]
            while state!=first:
                chain.append(state[0]);state=prev[state]
            return list(reversed(chain))
        for k in adj[j]:
            if k==i or not valid[k] or f[k]+.22<f[j]:continue
            delta=p[k]-p[j]; size=float(np.linalg.norm(delta))
            if size<1e-9:continue
            turn=0.
            if i!=-1:
                old=p[j]-p[i]; angle=np.clip(float(delta@old)/(size*np.linalg.norm(old)),-1.,1.)
                turn=.066*(1-angle)**1.6
            score=d+size*(1.+7.*(dev[k]/max(length,.07))**2)+turn
            uv=(j,k)
            if score<dist.get(uv,float("inf")):
                dist[uv]=score;prev[uv]=(i,j);heapq.heappush(todo,(score,j,k))
    raise core.FitError("找不到顺着网格走的后颈切线")

def cut_neck(p, fs, loops, rings, nose_id, inset):
    outer=np.asarray(rings["rim"])
    eyes=np.r_[rings["eye_l"],rings["eye_r"]]
    eye_y=float(np.mean(p[eyes,1])); eye_depth=float(np.min(p[eyes,2]))
    mouth=(float(np.mean(p[rings['mouth'],1])) if "mouth" in rings else float(p[nose_id,1]-.13))
    named={frozenset(a) for a in rings.values()}
    necks=[]
    for loop in loops:
        if frozenset(loop) in named:continue
        x,y,z=p[loop].T
        if np.quantile(y,.9)<mouth-.07 and np.mean(z)<eye_depth-.13 and np.ptp(x)>.09:
            necks.append(loop)
    if not necks:
        # Front-only meshes don't need trimming. If there is an ambiguous
        # rear area, retain the mesh instead of guessing and eating cheeks.
        return set(range(len(fs))), []
    neck=max(necks,key=lambda l:np.ptp(p[l,0]))
    incident=defaultdict(list)
    for i,face in enumerate(fs):
        for a,b in zip(face,(*face[1:],face[0])):incident[key(a,b)].append(i)
    rim_ids=set(np.concatenate(loops))
    seam=[]
    for side in (-1,1):
        end=int(neck[np.argmax(p[neck,0]*side)])
        xy=p[outer]
        ok=(xy[:,0]*side>.20)&(xy[:,1]<eye_y-.08)&(xy[:,1]>mouth-.055)
        if not np.any(ok):raise core.FitError("没找到脸侧与后颈的连接位置，请标记脸区。")
        opts=outer[ok]
        preferred=eye_depth-inset
        pivot=mouth+(eye_y-mouth)*.37
        score=((p[opts,2]-preferred)/.17)**2+((p[opts,1]-pivot)/.12)**2+.42*(abs(p[opts,0])/.5)**2
        found=None
        for start in opts[np.argsort(score)[:5]]:
            try:
                found=smooth_edge_path(p,incident,int(start),end,rim_ids,side,mouth,inset)
                break
            except core.FitError:pass
        if not found:raise core.FitError("未能可靠沿拓扑切后颈，请标记脸区。")
        seam.append(found)
    edges={key(a,b) for part in seam for a,b in zip(part,part[1:])}
    adj=defaultdict(list)
    for e,pair in incident.items():
        if len(pair)==2 and e not in edges:
            i,j=pair;adj[i].append(j);adj[j].append(i)
    first=next(i for i,f in enumerate(fs) if nose_id in f)
    owner={first}; todo=[first]
    while todo:
        for k in adj[todo.pop()]:
            if k not in owner:owner.add(k);todo.append(k)
    remove=set(range(len(fs)))-owner
    if not remove or len(remove)>.32*len(fs):
        raise core.FitError("切线未把后侧单独分开，未裁切。请标记脸区。")
    center=np.asarray([p[list(f)].mean(0) for f in fs])
    side_protect=(center[:,1]>mouth+.105)|(center[:,2]>eye_depth-.095)
    if any(side_protect[i] for i in remove):
        raise core.FitError("切线会影响侧脸或下颌正面，未裁切。请标记脸区。")
    fv=set(np.concatenate([fs[i] for i in owner]))
    if not set(eyes).issubset(fv) or not set(rings.get("mouth",[])).issubset(fv):
        raise core.FitError("切线与五官冲突，未裁切。")
    return owner,seam
