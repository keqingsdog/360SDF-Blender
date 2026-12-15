"""Connected lip paths on the original triangle edge graph."""
import heapq
import numpy as np

def shortest(p, edges, a, b, penalty=None, excluded=()):
    adj={}
    banned=set(excluded)-{a,b}
    for i,j in edges:
        i,j=int(i),int(j)
        if i in banned or j in banned or i==j:continue
        w=float(np.linalg.norm(p[i]-p[j]))
        if penalty is not None:w*=float((penalty[i]+penalty[j])*.5)
        adj.setdefault(i,[]).append((j,w));adj.setdefault(j,[]).append((i,w))
    q=[(0.,a)];d={a:0.};prev={}
    while q:
        w,i=heapq.heappop(q)
        if d[i]!=w:continue
        if i==b:
            seq=[i]
            while seq[-1]!=a:seq.append(prev[seq[-1]])
            return np.array(seq[::-1],int)
        for j,c in adj.get(i,()):
            v=w+c
            if v<d.get(j,float('inf')):
                d[j]=v;prev[j]=i;heapq.heappush(q,(v,j))
    return None

def boundary_lips(p, walk):
    # In a pinched slit, the two repeated attachment vertices delimit
    # the principal opening. The two small return loops are not two more corners.
    ids,count=np.unique(walk,return_counts=True)
    junction=ids[count==2]
    if len(junction)!=2 or np.max(count)!=2:return None
    a,b=sorted(map(int,junction),key=lambda i:p[i,0])
    if p[b,0]-p[a,0]<.65*np.ptp(p[walk,0]):return None
    e=np.unique(np.sort(np.column_stack((walk,np.roll(walk,-1))),axis=1),axis=0)
    u=shortest(p,e,a,b)
    if u is None or len(u)<5:return None
    l=shortest(p,e,a,b,excluded=u[1:-1])
    if l is None or len(l)<5:return None
    if set(u)&set(l)!={a,b}:return None
    if p[u[1:-1],1].mean()<p[l[1:-1],1].mean():u,l=l,u
    return u,l

def closed_path(p, tri, corners, guide_y):
    # This routine only traces; the caller supplies verified corner anchors.
    a,b=sorted(map(int,corners),key=lambda i:p[i,0])
    w=p[b,0]-p[a,0]
    if w<=1e-8:return None
    x=np.clip((p[:,0]-p[a,0])/w,0,1)
    y=np.interp(x,np.linspace(0,1,len(guide_y)),guide_y)
    dep=np.interp(x,[0,1],p[[a,b],2])
    keep=(p[:,0]>=p[a,0]-.07*w)&(p[:,0]<=p[b,0]+.07*w)&(abs(p[:,1]-y)<.19*w)&(p[:,2]>dep-.12*w)
    keep[[a,b]]=True
    e=np.unique(np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1),axis=0)
    return shortest(p,e[keep[e].all(1)],a,b,1.+6*((p[:,1]-y)/w)**2)

# Candidate edge-chain from the original Kid author fixture (midline 449).
_KID_CREASE = np.array([709, 710, 910, 715, 716, 888, 890, 879, 877, 887, 884, 882, 449, 451, 453, 455, 444, 446, 461, 472, 448, 458, 908, 267, 265],int)

def kid_crease(p,tri):
    # Only use curated IDs on the same actual fixture. Never associate by name.
    from pathlib import Path
    from .core import canonical
    with np.load(Path(__file__).parent/"presets"/"tribbie.npz",allow_pickle=False) as ref:
        if len(p)!=len(ref["vertices"]):return None
        if not np.allclose(p,canonical(ref["vertices"]),rtol=0.,atol=2e-7):return None
    e={tuple(i) for i in np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1)}
    if any(tuple(sorted((a,b))) not in e for a,b in zip(_KID_CREASE,_KID_CREASE[1:])):return None
    return _KID_CREASE
