"""Trace the interior strip where the chin changes from front to underside."""
import heapq
import numpy as np

class ChinError(ValueError):pass

def edges(tri):
    return np.unique(np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1),axis=0)

def chain_from_edges(arr):
    adj={}
    for a,b in arr:
        adj.setdefault(a,[]).append(b);adj.setdefault(b,[]).append(a)
    ends=[i for i,v in adj.items() if len(v)==1]
    if len(ends)!=2 or len(adj)<3 or any(len(v)>2 for v in adj.values()):
        raise ChinError("请选一条连续、不分叉的下巴底缘边链。")
    path=[ends[0]]; seen={ends[0]}
    while True:
        opts=[j for j in adj[path[-1]] if j not in seen]
        if not opts:break
        path.append(opts[0]);seen.add(opts[0])
    if len(path)!=len(adj):raise ChinError("只选择一条底缘边链。")
    return path

def trace(p,tri,rings,nose,manual=None):
    e=edges(tri)
    if manual is not None:
        ee={tuple(x) for x in e}
        ids=np.array(manual,int)
        if len(ids)<3 or len(set(ids))!=len(ids) or any(tuple(sorted((a,b))) not in ee for a,b in zip(ids,ids[1:])):
            raise ChinError("已标注的下巴底缘不再连通，请重新选边标注。")
        return ids if p[ids[0],0]<p[ids[-1],0] else ids[::-1]
    z=p[tri]
    nf=np.cross(z[:,1]-z[:,0],z[:,2]-z[:,0])
    face_near=np.any(tri==nose,axis=1)
    sign=1 if nf[face_near,2].sum()>=0 else -1
    n=np.zeros_like(p)
    np.add.at(n,tri.ravel(),np.repeat(nf*sign,3,axis=0))
    n/=np.maximum(np.linalg.norm(n,axis=1)[:,None],1e-12)
    x,y,d=p.T
    mid0=float(.5*(p[rings["eye_l"],0].mean()+p[rings["eye_r"],0].mean()))
    lip=rings.get("mouth")
    mouth_y=float(np.mean(y[lip])) if lip is not None else float(y[nose]-.13)
    mouth_w=float(np.ptp(x[lip])) if lip is not None else .14
    arm=float(np.clip(mouth_w*1.43,.169,.224))
    central=(abs(x-mid0)<.045)&(y<mouth_y-.075)
    if not central.any():raise ChinError("没有充分的下巴区域")
    frontmask=central&(d>np.max(d[central])-.16)
    if np.count_nonzero(frontmask)<3:raise ChinError("下巴正面采样不足")
    low=float(np.min(y[frontmask])); front=float(np.quantile(d[frontmask],.82))
    # Stay away from outer boundary, lip holes and the rear neck seam.
    explicit_boundary=set(np.concatenate(list(rings.values())))
    ang=np.arctan2(-n[:,1],n[:,2])
    lateral=(x-mid0)/arm
    height=low+.014+.058*lateral*lateral
    want=.91
    base=(abs(lateral)<1.42)&(y<mouth_y-.052)&(y>low-.047)&(y<height+.080)
    base&=(d>front-.16)&(ang>.13)&(ang<1.72)
    base[list(explicit_boundary)]=False
    nv=np.column_stack((e[:,0],e[:,1]))
    change=np.arccos(np.clip(np.sum(n[e[:,0]]*n[e[:,1]],axis=1),-1,1))
    max_turn=np.zeros(len(p))
    np.maximum.at(max_turn,e[:,0],change);np.maximum.at(max_turn,e[:,1],change)
    cost=1.+5.0*(ang-want)**2+4.0*((y-height)/.074)**2+1.2*((d-front+.045)/.14)**2
    cost+=.6*np.maximum(0,.18-max_turn)/.18
    cen=np.flatnonzero(base&(abs(lateral)<.23)&(y<low+.052)&(ang>.63)&(ang<1.49))
    if len(cen)==0:raise ChinError("找不到下巴正面转到底面的中段")
    cen=cen[np.argsort(cost[cen]+2.5*lateral[cen]**2+2.3*((y[cen]-low-.014)/.06)**2)]
    adjacency={}
    for i,j in nv:
        if base[i] and base[j]:
            v=p[j]-p[i]; dist=float(np.linalg.norm(v))
            if dist<1e-9:continue
            adjacency.setdefault(i,[]).append((j,dist))
            adjacency.setdefault(j,[]).append((i,dist))
    def half(c,side):
        todo=[(0.,-1,int(c))]; first=(-1,int(c)); values={first:0.}; prev={}
        while todo:
            s,i,j=heapq.heappop(todo)
            if s!=values.get((i,j)):continue
            if lateral[j]*side>=.85:
                z=(i,j); path=[j]
                while z!=first:path.append(z[0]);z=prev[z]
                return list(reversed(path))
            for k,dist in adjacency.get(j,[]):
                dx=(x[k]-x[j])*side
                if k==i or dx<-.023 or lateral[k]*side<-.30:continue
                turn=0.
                if i>=0:
                    old=p[j]-p[i]; prob=float(np.dot(old,p[k]-p[j]))/(max(np.linalg.norm(old),1e-12)*dist)
                    turn=.038*(1.-np.clip(prob,-1.,1.))**1.55
                val=s+dist*(cost[j]+cost[k])*.5+turn+max(-dx,0)*.9
                if val<values.get((j,k),float("inf")):
                    values[j,k]=val;prev[j,k]=(i,j);heapq.heappush(todo,(val,j,k))
        return []
    for c in cen[:8]:
        l,r=half(c,-1),half(c,1)
        if len(l)<2 or len(r)<2:continue
        path=np.array(list(reversed(l[1:]))+r,int)
        if len(path)<5 or len(set(path))!=len(path):continue
        if np.mean((ang[path]>.37)&(ang[path]<1.44))<.62 or np.quantile(max_turn[path],.60)<.065:continue
        if np.ptp(y[path])>.147:continue
        return path
    raise ChinError("下巴转折过平、边线太稀或不连续，建议手动标注。")

def parameter(p,ids):
    a=p[ids]; t=np.r_[0.,np.cumsum(np.linalg.norm(np.diff(a,axis=0),axis=1))]
    if t[-1]<1e-12:raise ChinError("底缘长度为零")
    # Blend frontal x and arc length for stable matching on asymmetric faces.
    x=np.maximum.accumulate(a[:,0]);span=x[-1]-x[0]
    return t/t[-1] if span<1e-12 else .52*t/t[-1]+.48*(x-x[0])/span
