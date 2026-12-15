"""Semantic constrained parameterization. Only NumPy (bundled in Blender)."""
from collections import defaultdict
import numpy as np

LABELS = dict(rim="外轮廓", eye_l="左侧眼眶", eye_r="右侧眼眶", brow_l="左眉孔", brow_r="右眉孔", mouth="唇缘")


class FitError(ValueError):
    pass


def area2(p):
    a=p[:,1]-p[:,0]; b=p[:,2]-p[:,0]
    return a[:,0]*b[:,1]-a[:,1]*b[:,0]


def ring_area(p):
    q=np.roll(p,-1,axis=0)
    return float(np.sum(p[:,0]*q[:,1]-p[:,1]*q[:,0]))


def canonical(v,axis="NEG_Y"):
    # The result always uses viewer-left/right and world-up in the local frame.
    if axis=="NEG_Y": out=v[:,[0,2,1]]*[1,1,-1]
    elif axis=="POS_Y": out=v[:,[0,2,1]]*[-1,1,1]
    elif axis=="POS_Z": out=v[:,[0,1,2]]
    elif axis=="NEG_Z": out=v[:,[0,1,2]]*[-1,1,-1]
    elif axis=="POS_X": out=v[:,[1,2,0]]
    elif axis=="NEG_X": out=v[:,[1,2,0]]*[-1,1,-1]
    else: raise FitError("未知脸朝向")
    lo=out.min(axis=0); hi=out.max(axis=0)
    s=hi[0]-lo[0]
    if s<1e-10 or hi[1]-lo[1]<1e-10: raise FitError("脸区尺寸或朝向异常。")
    out=(out-(lo+hi)*.5)/s
    return out


def arc(p,r):
    return np.r_[0.,np.cumsum(np.linalg.norm(p[r[1:]]-p[r[:-1]],axis=1))]


def section(loop,i,j,step):
    return loop[(i+step*np.arange((step*(j-i))%len(loop)+1))%len(loop)]


def tips(p,r,k):
    a=p[r]
    if k=="rim":
        # Center of forehead. Near-center chin chosen from the lower band.
        top=int(np.argmax(a[:,1]-.42*np.abs(a[:,0])))
        bottom=int(np.argmin(a[:,1]+.42*np.abs(a[:,0])))
        left=int(np.argmin(a[:,0]))
        right=int(np.argmax(a[:,0]))
        return [top,right,bottom,left]
    return [int(np.argmin(a[:,0])),int(np.argmax(a[:,0]))]


def ring_paths(p,r,k):
    ids=tips(p,r,k)
    if len(set(ids))!=len(ids): raise FitError(f"{LABELS[k]}尺度太小或关键点不可分辨。")
    if k=="rim":
        forward=sum((ids[(i+1)%4]-ids[i])%len(r) for i in range(4))==len(r)
        backward=sum((ids[i]-ids[(i+1)%4])%len(r) for i in range(4))==len(r)
        if not (forward or backward): raise FitError("外轮廓无法分为对称四段，检查脸朝向。")
        return [section(r,ids[i],ids[(i+1)%4],1 if forward else -1) for i in range(4)]
    path1=section(r,*ids,1); path2=section(r,*ids,-1)
    # Width-parametric comparison is insensitive to different tessellation
    # density. Height distinguishes upper/lower lip and eyelid; the depth
    # term helps where the slit is almost closed in a frontal projection.
    def score(q):
        a=p[q]
        t=arc(p,q); t/=max(t[-1],1e-15)
        probe=np.linspace(.15,.85,13)
        return np.interp(probe,t,a[:,1]).mean()+.04*np.interp(probe,t,a[:,2]).mean()
    return [path1,path2] if score(path1)>=score(path2) else [path2,path1]


def aligned_ring(p, rr, atlas, q, tr, k):
    a=ring_paths(p,rr,k); b=ring_paths(q,tr,k)
    result={}
    for src,dst in zip(a,b):
        x=arc(p,src); y=arc(q,dst)
        if x[-1]<1e-10 or y[-1]<1e-10: raise FitError(f"{LABELS[k]}包含零长度路径。")
        uv=np.column_stack([np.interp(y/y[-1],x/x[-1],atlas[src,i]) for i in range(2)])
        for j,u in zip(dst,uv): result[int(j)]=u
    return result


def nose(p, rings, manual):
    if "nose" in manual:
        ids=manual["nose"]
        if len(ids)!=1: raise FitError("SDF_NOSE 需要只包含鼻尖的一个顶点。")
        if any(ids[0] in a for a in rings.values()): raise FitError("鼻尖必须是脸内的顶点。")
        return int(ids[0])
    eye_z=np.mean(np.r_[p[rings["eye_l"],1],p[rings["eye_r"],1]])
    mouth_z=np.mean(p[rings["mouth"],1]) if "mouth" in rings else eye_z-.31
    span=eye_z-mouth_z
    if span<.07: raise FitError("眼口纵向间距过小，自动鼻尖不可靠。")
    chin_band=mouth_z+.29*span; upper=mouth_z+.83*span
    ids=np.flatnonzero((np.abs(p[:,0])<.053)&(p[:,1]>chin_band)&(p[:,1]<upper))
    if not len(ids): raise FitError("无法确认鼻尖，可在鼻尖顶点使用 SDF_NOSE 组。")
    h=p[ids,2]-.65*np.abs(p[ids,0])-.12*np.abs(p[ids,1]-(eye_z+mouth_z)*.5)
    best=int(ids[np.argmax(h)])
    return best


def solve_dirichlet(tri, seed, fixed, metric=None):
    # Positive symmetric weights in the seed chart; solve a scalar Laplacian
    # on each component of a displacement, not on absolute UV coordinates.
    n=len(seed)
    e=np.sort(np.vstack((tri[:,[0,1]],tri[:,[1,2]],tri[:,[2,0]])),axis=1)
    e=np.unique(e,axis=0)
    i,j=np.r_[e[:,0],e[:,1]],np.r_[e[:,1],e[:,0]]
    sample=seed if metric is None else metric
    dist=np.linalg.norm(sample[i]-sample[j],axis=1)
    med=float(np.median(dist))
    w=1/np.maximum(dist, max(med*.018,1e-8))
    diag=np.bincount(i,w,minlength=n)
    ids=np.array(sorted(fixed),int); mask=np.ones(n,bool);mask[ids]=False
    d=np.zeros_like(seed)
    d[ids]=np.array([fixed[int(k)] for k in ids])-seed[ids]
    ii=i[mask[i]&mask[j]]; jj=j[mask[i]&mask[j]]; ww=w[mask[i]&mask[j]]
    def op(a):
        return diag*a-np.bincount(ii,ww*a[jj],minlength=n)
    near=mask[i]&~mask[j]
    for dcol in d.T:
        rhs=np.bincount(i[near],w[near]*dcol[j[near]],minlength=n)
        x=np.zeros(n); r=rhs.copy(); z=r/diag; h=z.copy(); rz=r@z
        goal=max(np.linalg.norm(rhs)*5e-10,1e-12)
        for _ in range(min(1800,max(130,n))):
            if np.linalg.norm(r)<goal: break
            ah=op(h); den=h@ah
            if den<=0: raise FitError("UV 求解矩阵不稳定。")
            step=rz/den
            x+=step*h; r-=step*ah; z=r/diag
            rr=z@r
            h=z+(rr/rz)*h
            rz=rr
        if np.linalg.norm(r)>goal*50: raise FitError("UV 内部平滑未收敛。")
        dcol[mask]=x[mask]
    out=seed+d
    out[ids]=[fixed[int(k)] for k in ids]
    return out


def initial_similarity(seed, fixed):
    ids=np.array(sorted(fixed),int)
    x=seed[ids]
    y=np.array([fixed[int(k)] for k in ids])
    xc=x.mean(0); yc=y.mean(0)
    u,s,v=np.linalg.svd((x-xc).T@(y-yc))
    factor=s.sum()/max(np.sum((x-xc)**2),1e-15)
    return ((seed-xc)@(u@v))*factor+yc


def quality(tri, uv):
    signed=area2(uv[tri])
    tol=max(float(np.ptp(uv,axis=0).prod())*1e-12,1e-16)
    orient=1 if np.median(signed)>=0 else -1
    return int(np.sum(signed*orient < -tol)),int(np.sum(np.abs(signed)<=tol))


def _segment_hit(a,b,c,d,eps):
    # Include touching and collinear overlap on non-adjacent outline edges.
    if np.any(np.maximum(np.minimum(a,b),np.minimum(c,d))>
              np.minimum(np.maximum(a,b),np.maximum(c,d))+eps):return False
    def turn(p,q,r):
        z=q-p; y=r-p
        return z[0]*y[1]-z[1]*y[0]
    t=(turn(a,b,c),turn(a,b,d),turn(c,d,a),turn(c,d,b))
    tol=eps*max(np.linalg.norm(b-a),np.linalg.norm(d-c),eps)
    return (min(t[:2])<=tol and max(t[:2])>=-tol and
            min(t[2:])<=tol and max(t[2:])>=-tol)


def audit_boundary(rings,uv):
    edges=[]
    for ids in rings.values():
        edges.extend(zip(ids,np.roll(ids,-1)))
    if len(edges)>12000: raise FitError("边界超过 12000 边；请缩小脸区，避免长时间验证。")
    if not edges:return
    e=np.asarray(edges,dtype=int)
    a,b=uv[e[:,0]],uv[e[:,1]]
    low,high=np.minimum(a,b),np.maximum(a,b)
    eps=float(np.ptp(uv,axis=0).max())*1e-8
    lengths=np.linalg.norm(b-a,axis=1)
    # Same inclusive contact test as the scalar sweep, batched with a
    # bounded working set. Adjacent edges are the only exclusions.
    order=np.argsort(low[:,0],kind="stable")
    e,a,b,low,high,lengths=[x[order] for x in (e,a,b,low,high,lengths)]
    def turn(p,q,r):
        z=q-p; y=r-p
        return z[:,0]*y[:,1]-z[:,1]*y[:,0]
    last=np.searchsorted(low[:,0],high[:,0]+eps,side="right")
    for start in range(0,len(e),32):
        end=min(start+32,len(e))
        stop=int(np.max(last[start:end]))
        ix=np.arange(start,end); jx=np.arange(start,stop)
        ok=(jx[None,:]>ix[:,None]) & (jx[None,:]<last[ix,None])
        ok&=(low[ix,None,1]<=high[None,jx,1]+eps)&(low[None,jx,1]<=high[ix,None,1]+eps)
        for i,j in ((0,0),(0,1),(1,0),(1,1)):
            ok&=e[ix,None,i]!=e[None,jx,j]
        rr,cc=np.nonzero(ok)
        if not len(rr):continue
        i,j=ix[rr],jx[cc]
        t1,t2=turn(a[i],b[i],a[j]),turn(a[i],b[i],b[j])
        t3,t4=turn(a[j],b[j],a[i]),turn(a[j],b[j],b[i])
        tol=eps*np.maximum(np.maximum(lengths[i],lengths[j]),eps)
        if np.any((np.minimum(t1,t2)<=tol)&(np.maximum(t1,t2)>=-tol)&
                  (np.minimum(t3,t4)<=tol)&(np.maximum(t3,t4)>=-tol)):
            raise FitError("生成 UV 的轮廓交叉或相切；未写入。请选择更接近的模板。")


def soft_topology(tri,n):
    """Separate edge walks at a pinched boundary vertex without editing mesh."""
    edges=defaultdict(list); next_edge={}
    adj=[set() for i in range(n)]
    for f in tri:
        a,b,c=map(int,f)
        if len(set((a,b,c)))!=3:raise FitError("面片包含重复顶点。")
        for i,j,k in ((a,b,c),(b,c,a),(c,a,b)):
            edges[min(i,j),max(i,j)].append((i,j))
            next_edge[i,j]=(j,k)
            adj[i].add(j);adj[j].add(i)
    if any(len(es)>2 or (len(es)==2 and es[0]==es[1]) for es in edges.values()):
        raise FitError("脸皮有非流形边或相邻面方向冲突。请先清理网格并统一法线。")
    seen={0}; stack=[0]
    while stack:
        for i in adj[stack.pop()]:
            if i not in seen:seen.add(i);stack.append(i)
    if len(seen)!=n:raise FitError("脸区必须是连通的皮肤，不能含分离的眼球、牙齿或其他附件。")
    boundary={es[0] for es in edges.values() if len(es)==1}
    if not boundary:raise FitError("未找到脸皮外边界。请指定脸区（SDF_FACE 顶点组或选面）。")
    todo=set(boundary); out=[]
    while todo:
        start=min(todo); step=start; walk=[]
        while True:
            if step not in todo:raise FitError("非流形边界无法拆分。")
            todo.remove(step); walk.append(step[0])
            step=next_edge[step]
            for _ in range(1+len(adj[step[0]])):
                if step in boundary: break
                step=next_edge[step[::-1]]
            else:raise FitError("无法跟踪脸区边界。")
            if step==start: break
        if len(walk)<3:raise FitError("边界过短。")
        out.append(np.asarray(walk,int))
    return out


class RimMarkError(FitError):
    pass


def soft_rings(p,loops,manual):
    lens=[np.linalg.norm(p[np.roll(l,-1)]-p[l],axis=1).sum() for l in loops]
    rim=int(np.argmax(lens))
    if "rim" in manual:
        exact=[i for i,loop in enumerate(loops) if set(loop)==set(manual["rim"])]
        if len(exact)!=1:
            marked=set(manual["rim"])
            closest=min((set(loop) for loop in loops),key=lambda loop:len(loop^marked))
            raise RimMarkError(f"手动外轮廓不匹配：与最接近的网格边界相比，多 {len(marked-closest)} 个点、少 {len(closest-marked)} 个点（按清理后网格计）。请核对该组是否为脸区最外一整圈。")
        rim=exact[0]
    rings={"rim":loops[rim]}; mouth=[]
    sides={-1:[],1:[]}; extras=[]
    for i,q in enumerate(loops):
        if i==rim:continue
        mid=p[q].mean(0); span=np.ptp(p[q],axis=0)
        if abs(mid[0])<.135 and mid[1]<-.12 and mid[2]>np.quantile(p[np.abs(p[:,0])<.18,2],.48):
            mouth.append(q)
        elif .105<abs(mid[0])<.45 and span[0]>.03 and abs(mid[1])<.54:
            sides[-1 if mid[0]<0 else 1].append((mid[1],span[1],q))
        else: extras.append(q)
    for sig,side in ((-1,"l"),(1,"r")):
        found=sorted(sides[sig],key=lambda x:x[0])
        if found:rings["eye_"+side]=found[0][2]
        if len(found)>1:rings["brow_"+side]=found[1][2]
        extras.extend(x[2] for x in found[2:])
    if mouth:rings["mouth"]=max(mouth,key=lambda q:np.ptp(p[q,0]))
    for k in ("eye_l","eye_r","brow_l","brow_r","mouth"):
        if k in manual:
            q=np.array(manual[k],dtype=int)
            matches=[r for r in loops if set(r)==set(q)]
            if matches:rings[k]=matches[0]
            else:
                if len(q)<3: raise FitError(f"{LABELS[k]} 至少标 3 个顶点。")
                # Marked features may be material lines on an uncut mesh.
                ctr=p[q,:2].mean(0); xy=p[q,:2]-ctr
                rings[k]=q[np.argsort(np.arctan2(xy[:,1],xy[:,0]))]
    if "eye_l" not in rings or "eye_r" not in rings:
        raise FitError("未找到两侧眼眶。检查朝向，或把眼眶顶点放入 SDF_EYE_L / SDF_EYE_R（画面左右）。")
    return rings, bool(len(mouth)>1 or ("mouth" in rings and
                        len(set(rings["mouth"]))!=len(rings["mouth"]))), len(extras)


def infer_mouth(p,rings,nose_id):
    """Find lip-band guides on an uncut rest face, based on the central crease."""
    eye_span=abs(p[rings["eye_r"],0].mean()-p[rings["eye_l"],0].mean())
    nx,ny,nz=p[nose_id]
    # Visible chin uses the central/front part of the face, not neck rim.
    q=np.flatnonzero((np.abs(p[:,0]-nx)<.14)&(p[:,2]>nz-.23)&(p[:,1]<ny))
    if len(q)<9:raise FitError("没有足够的嘴部网格可识别；可用 SDF_MOUTH 标注上下唇。")
    chin=p[q,1].min()
    lower=ny-chin
    rows=q[(np.abs(p[q,0]-nx)<.014)&(p[q,1]<ny-.30*lower)&
           (p[q,1]>ny-.69*lower)&(p[q,2]>nz-.115)]
    if not len(rows):raise FitError("闭口唇线无法可靠定位；可用 SDF_MOUTH 标注上下唇。")
    # Prefer the valley over the lip protrusions, with a realistic position prior.
    val=(p[rows,2]-nz)+.60*np.abs(p[rows,1]-(ny-.49*lower))
    mid=p[rows[int(np.argmin(val))],1]
    width=float(np.clip(eye_span*.32,.092,.24))
    result=[]
    for sign in (1,-1):
        path=[]
        for x in np.linspace(-width/2,width/2,9):
            wanted=np.array([nx+x,mid+sign*.018*min(1.,lower/.23)])
            xy=p[q,:2]-wanted
            dist=xy[:,0]**2+2.4*xy[:,1]**2
            dist+=.18*np.maximum(0,nz-.13-p[q,2])**2
            j=int(q[np.argmin(dist)])
            if j not in path:path.append(j)
        if len(path)<5:raise FitError("唇边细分太少，无法可靠对齐。")
        result.append(np.array(path,int))
    if len(set(result[0]).intersection(result[1]))>2:
        raise FitError("不能区分上下唇；请用 SDF_MOUTH 标出唇边。")
    return result


def _sample_path(p, ids, field, t):
    a=arc(p,ids)
    return np.column_stack([np.interp(t,a/max(a[-1],1e-14),field[ids,j]) for j in range(2)])


def _proportional_motion(uv,features,radius):
    p=[];motion=[];regularizer=[]
    width=max(float(np.ptp(uv,axis=0).max()),1e-14)
    scale=width*radius*.5
    for ids,vec,gain,reach in features:
        if len(ids)>30:
            ids0=ids
            indices=[0]
            d=np.linalg.norm(uv[ids]-uv[ids[0]],axis=1)
            for _ in range(26):
                ix=int(np.argmax(d))
                if d[ix]<width*.017:break
                indices.append(ix)
                d=np.minimum(d,np.linalg.norm(uv[ids0]-uv[ids0[ix]],axis=1))
            indices=np.array(indices,int)
            ids=ids[indices];vec=vec[indices]
        p.extend(uv[ids]);motion.extend(vec);regularizer.extend([.08/gain]*len(ids))
    p=np.asarray(p); motion=np.asarray(motion)
    def kernel(x,y):
        xy=x[:,None]-y[None]
        d=np.linalg.norm(xy,axis=2)/(max(scale,1e-12)*2)
        k=np.maximum(0,1-d)
        # Wendland C2: smooth at the handles, zero outside the influence radius.
        return k**4*(4*d+1)
    K=kernel(p,p)
    K[np.diag_indices_from(K)]+=np.asarray(regularizer)
    w=np.linalg.solve(K,motion)
    return np.vstack([kernel(uv[i:i+4096],p)@w for i in range(0,len(uv),4096)])


def fit_soft(v_ref,tri_ref,uv_ref,marks_ref,axis_ref,v_tgt,tri_tgt,seed,marks_tgt,axis_tgt,
             strength=.76,radius=.46,shape=.35, symmetry=.55, keep_axes=False):
    if not all(np.isfinite(a).all() for a in (v_ref,v_tgt,uv_ref,seed)):
        raise FitError("网格或 UV 含无效数值。")
    r=canonical(v_ref,axis_ref);t=canonical(v_tgt,axis_tgt)
    boundaries_r=soft_topology(tri_ref,len(r));boundaries_t=soft_topology(tri_tgt,len(t))
    rr,r_complex,r_extra=soft_rings(r,boundaries_r,marks_ref)
    tr,t_complex,t_extra=soft_rings(t,boundaries_t,marks_tgt)
    if quality(tri_ref,uv_ref)!=(0,0):raise FitError("模板 UV 有翻面或面积为零的面。")
    if quality(tri_tgt,seed)!=(0,0):raise FitError("初始展开有翻面或退化。请换另一种初始展开，或限定脸区。")
    rn,tn=nose(r,rr,marks_ref),nose(t,tr,marks_tgt)
    base={}
    for k in ("rim","eye_l","eye_r"):
        base.update(aligned_ring(r,rr[k],uv_ref,t,tr[k],k))
    u=preserve_similarity(seed,base) if keep_axes else initial_similarity(seed,base)
    axmid=np.flatnonzero(np.abs(t[:,0])<.002)
    center=float((uv_ref[rr["eye_l"],0].mean()+uv_ref[rr["eye_r"],0].mean())*.5)
    if symmetry>0 and len(axmid):u[:,0]+=(center-np.median(u[axmid,0]))*symmetry
    orders=prepare_order(u)
    original_order=prepare_order(seed) if keep_axes else orders
    sharp=sharp_corners(boundaries_t,u)
    features=[]; counts={}; used_mouth=False
    def add(k, desired, gain,reach, shape_weight):
        ids=np.asarray(list(desired),int); dest=np.array(list(desired.values()))
        displacement=dest-u[ids]
        # Separate feature translation from shape matching. Shape influence
        # is small by default, so a round eye does not become a narrow eye.
        mean=displacement.mean(0)
        vec=(mean+shape_weight*(displacement-mean))*gain
        features.append((ids,vec,6.0,reach));counts[k]=len(ids)
    for k in ("rim","eye_l","eye_r","brow_l","brow_r"):
        if k in rr and k in tr:
            feat=aligned_ring(r,rr[k],uv_ref,t,tr[k],k)
            add(k,feat,.80 if k=="rim" else .90,.85 if k=="rim" else 1.,
                max(shape,.48) if k=="rim" else shape)
    try:
        ra=(infer_mouth(r,rr,rn) if "mouth" not in rr or r_complex and "mouth" not in marks_ref
            else ring_paths(r,rr["mouth"],"mouth"))
        ta=(infer_mouth(t,tr,tn) if "mouth" not in tr or t_complex and "mouth" not in marks_tgt
            else ring_paths(t,tr["mouth"],"mouth"))
        used_mouth=("mouth" not in rr or "mouth" not in tr or r_complex or t_complex)
        lips={}
        for src,dst in zip(ra,ta):
            y=arc(t,dst); uv=_sample_path(r,src,uv_ref,y/max(y[-1],1e-14))
            for i,z in zip(dst,uv):lips.setdefault(int(i),[]).append(z)
        add("mouth",{i:np.mean(z,0) for i,z in lips.items()},.83,.87,shape)
    except FitError as err:
        raise FitError(f"{err} 未写入。")
    add("nose",{tn:uv_ref[rn]},.98,1.10,0.)
    d=_proportional_motion(u,features,radius)
    if symmetry>0:
        d=balance_mirror(t,u,d,symmetry,center)
    if not np.isfinite(d).all():raise FitError("求解结果异常。")
    def check(candidate):
        stored=candidate.astype(np.float32).astype(float)
        if quality(tri_tgt,stored)!=(0,0):raise FitError("三角翻面或退化")
        audit_boundary({str(i):v for i,v in enumerate(boundaries_t)},stored)
        audit_order(stored,orders);audit_order(stored,original_order)
        audit_sharp(stored,sharp)
    last_reason=""
    factors=np.full(len(u),strength)
    base_tri=area2(u[tri_tgt])
    sign=1 if np.median(base_tri)>=0 else -1
    st=sharp[0]
    edge=np.sort(np.vstack((tri_tgt[:,[0,1]],tri_tgt[:,[1,2]],tri_tgt[:,[2,0]])),axis=1)
    edge=np.unique(edge,axis=0)
    # Brake near the prospective fold/corner, not on the whole face. Each
    # iteration reprojects U/V order and checks the actual stored float32 UV.
    found=False
    for _ in range(38):
        result=project_order(u+factors[:,None]*d,orders) if strength else u.copy()
        try:
            check(result);found=True;break
        except FitError as e:
            last_reason=str(e)
        a=area2(result[tri_tgt]); b=area2(result[st]) if len(st) else np.empty(0)
        ix=np.unique(np.r_[tri_tgt[a*sign<=np.maximum(np.abs(base_tri)*.025,2e-13)].ravel(),
                                st[b*sharp[1]<=0].ravel()])
        if len(ix)==0:break
        nearby=np.zeros(len(u),bool);nearby[ix]=True
        one=edge[nearby[edge].any(axis=1)].ravel()
        factors[np.unique(one)]*=.66
    if not found:
        # Globally reduce the strength for crossings that do not identify a
        # particular local triangle (for example close disjoint boundaries).
        trial=strength
        for _ in range(24):
            result=project_order(u+d*trial,orders) if strength else u.copy()
            try:
                check(result);factors[:]=trial;found=True;break
            except FitError as e:last_reason=str(e)
            trial*=.8
    if not found:raise FitError("无法在保形约束下产生安全结果：" + last_reason)
    achieved=float(np.median(factors))
    return result,dict(rings={k:v for k,v in counts.items() if k!="nose"},
                       nose_target=tn,nose_reference=rn,folds=0,degenerate=0,
                       strength=achieved,min_strength=float(np.min(factors)),lip_band=used_mouth,extra_boundaries=t_extra+r_extra,
                       max_movement=float(np.linalg.norm(result-u,axis=1).max()),
                       nose_before=float(np.linalg.norm(u[tn]-uv_ref[rn])),
                       nose_after=float(np.linalg.norm(result[tn]-uv_ref[rn])),
                       sharp=len(sharp[0]),
                       local_fraction=float(np.mean(np.linalg.norm(d,axis=1)>1e-8)))

def convex_seed(v, tri, axis):
    p=canonical(v,axis)
    loops=soft_topology(tri,len(v))
    lens=[arc(p,np.r_[l,l[0]])[-1] for l in loops]
    outer=int(np.argmax(lens))
    b=loops[outer]
    # Put only the outer boundary on an oval and temporarily cap the openings.
    # Positive weights give a stable, fold-resistant map even where the 3D
    # neckline turns behind the camera. No cap or geometry is saved.
    aux=list(tri.tolist()); metric=list(p.tolist())
    for idx,loop in enumerate(loops):
        if idx==outer:continue
        center=len(metric);metric.append(p[loop].mean(0).tolist())
        aux.extend((int(j),int(i),center) for i,j in zip(loop,np.roll(loop,-1)))
    metrics=np.asarray(metric)
    seed=np.zeros((len(metrics),2),float)
    pins={}
    for order,ids in enumerate(ring_paths(p,b,"rim")):
        dist=arc(p,ids)
        # Start at forehead; increasing angles go clockwise in UV.
        theta=np.pi/2-(order+dist/max(dist[-1],1e-14))*np.pi/2
        for i,x,y in zip(ids,np.cos(theta),.77*np.sin(theta)):
            pins[int(i)]=[x,y]
    return solve_dirichlet(np.asarray(aux,int),seed,pins,metrics)[:len(v)]


def prepare_order(base):
    """Global U/V order; float noise already below baseline threshold is a tie."""
    orders=[]
    for c in range(2):
        ix=np.argsort(base[:,c],kind="stable")
        z=base[ix,c]
        width=max(float(np.ptp(z)),1e-10)
        tol=max(width*1e-6,1.2e-7)
        # Exact ties can share a mutable coordinate; do not collapse a band
        # of merely close points, because tiny triangles rely on those gaps.
        blocks=np.r_[0,np.cumsum(np.diff(z)>0)]
        cnt=np.bincount(blocks)
        means=np.bincount(blocks,weights=z)/cnt
        margin=(means-means[0])*.20
        orders.append((ix,blocks,cnt,margin,tol,z))
    return orders


def project_order(u,orders):
    """Least-squares projection with a positive fraction of original spacing."""
    v=u.copy()
    for c,(ix,groups,weights,margin,_,z) in enumerate(orders):
        proposal=np.bincount(groups,weights=u[ix,c])/weights-margin
        stack=[]
        for k,(p,w) in enumerate(zip(proposal,weights)):
            stack.append([k,k+1,float(p)*int(w),int(w)])
            while len(stack)>1 and stack[-2][2]*stack[-1][3]>stack[-1][2]*stack[-2][3]:
                a,b=stack[-2:]
                stack[-2:]=[[a[0],b[1],a[2]+b[2],a[3]+b[3]]]
        dest=np.empty(len(weights))
        for lo,hi,total,w in stack:dest[lo:hi]=total/w
        v[ix,c]=(dest+margin)[groups]
    return v


def audit_order(u,orders):
    for c,(ix,_,_,_,tol,base) in enumerate(orders):
        z=u[ix,c].astype(np.float32).astype(float)
        # For all substantial pairs use a suffix-min certificate. Near an
        # axis, permit only float-scale ties, never a substantial reversal.
        after=np.searchsorted(base,base+tol,side="right")
        check=after<len(z)
        suffix=np.minimum.accumulate(z[::-1])[::-1]
        if np.any(suffix[after[check]]<=z[check]) or np.any(np.diff(z)<-tol):
            raise FitError("UV 象限规则未通过，未写入。")


def preserve_similarity(seed,fixed):
    ids=np.asarray(sorted(fixed),int)
    x=seed[ids];y=np.asarray([fixed[int(i)] for i in ids])
    xc=x.mean(0); yc=y.mean(0)
    s=float(np.sum((x-xc)*(y-yc))/max(np.sum((x-xc)**2),1e-15))
    if s<=0:raise FitError("原 UV 可能倒置或旋转，无法在锁定坐标顺序时旋转它。请用自动展开。")
    return (seed-xc)*s+yc


def balance_mirror(p,uv,d,amount,center):
    if amount<=0:return d
    pos=np.flatnonzero(p[:,0]>.015); neg=np.flatnonzero(p[:,0]<-.015)
    if not len(pos) or not len(neg):return d
    a=p[pos]
    b=p[neg]*np.array([-1,1,1])
    def nearest(x,y):
        ix=[]; ds=[]
        for k in range(0,len(x),256):
            z=x[k:k+256,None,:]-y[None,:,:]
            norms=np.sum(z*z,axis=2)
            w=np.argmin(norms,axis=1); ix.extend(w);ds.extend(norms[np.arange(len(w)),w])
        return np.array(ix),np.array(ds)
    pn,dist=nearest(a,b); np_,_=nearest(b,a)
    subset=np.flatnonzero((np_[pn]==np.arange(len(pn)))&(dist<.09**2))
    uu=uv+d
    if not len(subset):return d
    side_i,side_j=pos[subset],neg[pn[subset]]
    width=float(np.ptp(uv[:,0]))
    reliable=dist[subset]<.014**2
    vis_center=np.median(uv[np.abs(p[:,0])<.002,0]) if np.any(np.abs(p[:,0])<.002) else center
    prior=np.hypot(uv[side_i,0]+uv[side_j,0]-2*vis_center,uv[side_i,1]-uv[side_j,1])
    protect=bool(np.any(reliable) and np.median(prior[reliable])<width*.0015)
    for z in subset:
        i,j=pos[z],neg[pn[z]]
        # Weight reliable pairs and preserve the two individual 3D contours.
        t=(.5 if protect and dist[z]<.014**2 else amount*.5*(1.-dist[z]/.09**2))
        err=np.array([2*center-uu[i,0]-uu[j,0],uu[j,1]-uu[i,1]])
        d[i]+=t*err
        d[j]+=t*err*np.array([1,-1])
    mids=np.flatnonzero(np.abs(p[:,0])<.002)
    d[mids,0]+=(1. if protect else amount*.7)*(center-uu[mids,0])
    return d


def seed_repair_ordered(seed,tri):
    """Small pre-existing UV defects may be repairable without reversing order."""
    folds,deg=quality(tri,seed)
    if folds+deg==0:return seed
    if folds+deg>max(4,len(tri)*.004):raise FitError("原 UV 已有较多翻面；无法作为保形起点，请切换自动展开。")
    order=prepare_order(seed)
    width=float(np.ptp(seed,axis=0).max()); center=seed.mean(0)
    v=(seed-center)/width; initial=v.copy()
    os=prepare_order(initial)
    sign=1 if np.median(area2(v[tri]))>0 else -1
    floor=max(float(np.median(np.abs(area2(v[tri]))))*.001,2e-8)
    for it in range(600):
        bad=np.flatnonzero(sign*area2(v[tri])<floor)
        if len(bad)==0:break
        for k in bad:
            f=tri[k];a,b,c=v[f]
            val=sign*((b-a)[0]*(c-a)[1]-(b-a)[1]*(c-a)[0])
            if val>=floor:continue
            g=np.stack((b-c,c-a,a-b))[:,[1,0]]*np.array([sign,-sign])
            num=np.sum(g*g)
            if num>1e-14:v[f]+=1.12*(floor-val)/num*g
        v=project_order(v,os)
    out=v*width+center
    if quality(tri,out)!=(0,0) or np.linalg.norm(v-initial,axis=1).max()>.012:
        raise FitError(f"原 UV 有 {folds} 个翻面、{deg} 个退化，无法在原坐标顺序内安全修复。请切换自动重新展开。")
    audit_order(out,order)
    return out

def sharp_corners(loops,uv):
    """Remember the convex/concave sign at salient eye and outline corners."""
    t=np.vstack([np.column_stack((np.roll(q,1),q,np.roll(q,-1))) for q in loops])
    a=uv[t[:,1]]-uv[t[:,0]]; b=uv[t[:,2]]-uv[t[:,1]]
    mag=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    signed=a[:,0]*b[:,1]-a[:,1]*b[:,0]
    keep=(mag>1e-15)&(np.abs(signed)>.26*mag)
    return t[keep],np.sign(signed[keep])


def audit_sharp(uv,sharp):
    t,sign=sharp
    a=uv[t[:,1]]-uv[t[:,0]]; b=uv[t[:,2]]-uv[t[:,1]]
    if np.any((a[:,0]*b[:,1]-a[:,1]*b[:,0])*sign<=0):
        raise FitError("出现尖角朝向反转，已停止写入。")


def feature_targets(r, rt, uv, rm, p, tt, tm,smooth_lips=True, *, semantic_lips=True):
    rb=soft_topology(rt,len(r)); tb=soft_topology(tt,len(p))
    rr,rc,_=soft_rings(r,rb,rm); tr,tc,_=soft_rings(p,tb,tm)
    rn,tn=nose(r,rr,rm),nose(p,tr,tm)
    ds={k:aligned_ring(r,rr[k],uv,p,tr[k],k) for k in ("rim","eye_l","eye_r")}
    for k in ("brow_l","brow_r"):
        if k in rr and k in tr:ds[k]=aligned_ring(r,rr[k],uv,p,tr[k],k)
    from .mouth import boundary_lips, kid_crease
    def lip(q, rings, n, complex_lips, marks):
        if semantic_lips and "mouth" in rings and complex_lips and "mouth" not in marks:
            physical=boundary_lips(q,rings["mouth"])
            if physical is not None:
                return physical,True
        if "mouth" not in rings or complex_lips and "mouth" not in marks:
            return infer_mouth(q,rings,n),False
        return ring_paths(q,rings["mouth"],"mouth"),True
    ref_lip,r_ok=lip(r,rr,rn,rc,rm); target_lip,t_ok=lip(p,tr,tn,tc,tm)
    rk=kid_crease(r,rt) if semantic_lips and "mouth" not in rm and "mouth" not in rr else None
    tk=kid_crease(p,tt) if semantic_lips and "mouth" not in tm and "mouth" not in tr else None
    def xparam(q, ids):
        x=np.maximum.accumulate(q[ids,0]);return (x-x[0])/max(x[-1]-x[0],1e-9)
    def xy(src, ids, t):
        v=xparam(src,ids)
        return np.column_stack([np.interp(t,v,uv[ids,j]) for j in range(2)])
    if rk is not None and t_ok:
        tu,tl=target_lip
        # One chart centre; use the target opening as a small positive
        # separation instead of pinning both physical sides onto one line.
        span=float(np.ptp(uv[rk,0]))
        ts=np.linspace(0.,1.,41)
        aperture=np.interp(ts,xparam(p,tu),p[tu,1])-np.interp(ts,xparam(p,tl),p[tl,1])
        gap=span*np.clip(np.max(aperture)/max(np.ptp(p[tu,0]),1e-9),.014,.45)
        for k,ids,sign in (("upper",tu,1),("lower",tl,-1)):
            a=xparam(p,ids)
            goals=xy(r,rk,a)
            goals[:,1]+=sign*gap*.5*np.maximum(0,np.sin(np.pi*a))
            ds[k]=dict(zip(ids,goals))
    elif tk is not None and r_ok:
        tu,tl=ref_lip
        a=xparam(p,tk);goals=.5*(xy(r,tu,a)+xy(r,tl,a))
        ds["upper"]=ds["lower"]=dict(zip(tk,goals))
    elif smooth_lips and r_ok and t_ok:
        ds.update(lip_guides(r,uv,ref_lip,p,target_lip))
    else:
        for name,a,b in zip(("upper","lower"),ref_lip,target_lip):
            y=arc(p,b)
            ds[name]=dict(zip(b,_sample_path(r,a,uv,y/max(y[-1],1e-14))))
    ds["nose"]={tn:uv[rn]}
    return ds,tb


def lip_guides(r,uv,ref_lip,p,target_lip):
    ru,rl=ref_lip; tu,tl=target_lip
    if len(set(tu)&set(tl))!=2 or len(set(ru)&set(rl))!=2:
        raise FitError("上下唇没有明确共享嘴角，请标完整唇缘。")
    def geometric_width(q,a):
        return q[a[-1],0]-q[a[0],0]
    if min(geometric_width(p,tu),geometric_width(r,ru))<.015:
        raise FitError("无法可靠定位两侧嘴角")
    base=uv[ru[[0,-1]]]
    span=base[1,0]-base[0,0]
    if abs(span)<1.e-6:raise FitError("模板嘴角 UV 宽度过小")
    def curve(ids,t):
        ss=(uv[ids,0]-base[0,0])/span
        k=np.argsort(ss,kind="stable")
        return np.interp(t,ss[k],uv[ids[k],1])
    samples=np.linspace(0,1,65)
    cup=curve(ru,samples); clo=curve(rl,samples)
    sign=1 if float(np.median((cup-clo)[10:-10]))>=0 else -1
    ref_gap=max(np.max(sign*(cup-clo)),abs(span)*.009)
    def geom_y(ids):
        x=(p[ids,0]-p[tu[0],0])/geometric_width(p,tu)
        return np.interp(samples,x,p[ids,1])
    # Detect true opening from anatomical XY, not the distorted seed UV.
    g=geom_y(tu)-geom_y(tl)
    aperture=float(np.clip(np.quantile(np.maximum(g,0),.88)/geometric_width(p,tu),.020,.68))
    sref=float(np.clip(ref_gap/abs(span),.014,.60))
    # Give near-closed template a small positive aperture, not two off-centre
    # lobes. More-open models retain most of their relative opening.
    gap=abs(span)*max(sref,aperture*(.84 if aperture>.10 else .67))
    mid=(cup+clo)*.5
    result={}
    for k,ids,side in (("upper",tu,1),("lower",tl,-1)):
        t=np.clip((p[ids,0]-p[tu[0],0])/geometric_width(p,tu),0.,1.)
        # Strictly ordered samples even around corners, without matching
        # vertices 1:1 or depending on the density of the other lip.
        arc_t=arc(p,ids); t=.93*t+.07*arc_t/max(arc_t[-1],1e-12)
        y=np.interp(t,samples,mid)
        y+=side*sign*.5*gap*np.maximum(np.sin(np.pi*t),0.)**.78
        y[[0,-1]]=base[:,1]
        result[k]=dict(zip(ids,np.c_[base[0,0]+span*t,y]))
    return result


def feature_errors(uv, guides):
    return {k: float(np.sqrt(np.mean(np.sum((uv[list(d)]-list(d.values()))**2,axis=1))))
            for k,d in guides.items()}


def fit_affine(uv, pins):
    ids=np.asarray(list(pins),int); points=uv[ids]
    cen=points.mean(0); dst=np.asarray(list(pins.values()))
    dcen=dst.mean(0)
    m=np.linalg.lstsq(points-cen,dst-dcen,rcond=None)[0]
    if np.linalg.det(m)<=1e-12:raise FitError("UV 坐标轴方向异常")
    sing=np.linalg.svd(m,compute_uv=False)
    if sing[-1]/sing[0]<.15:raise FitError("整体展开压缩过大")
    return (uv-cen)@m+dcen


def repair_chart(chart,tri,orientation,max_move=.035,pins=(),reference=None):
    """Repair seed prior to establishing its intrinsic U/V ranks."""
    cen=chart.mean(0); width=float(np.ptp(chart,axis=0).max())
    x=(chart-cen)/width; orig=x.copy()
    if reference is None:
        floor=np.full(len(tri),max(float(np.median(abs(area2(x[tri]))))*.025,3e-7))
    else:
        # Dense inner lip triangles are naturally much smaller than the
        # forehead; a global floor would force a local blow-up.
        a0=abs(area2((reference/width)[tri]))
        floor=np.maximum(a0*.0018,7e-10)
    adjustable=np.ones(len(x));adjustable[list(pins)]=0.
    if len(pins):
        initial=orientation*area2(x[tri])
        blocked=np.all(adjustable[tri]==0,axis=1)
        if np.any(blocked & (initial<floor*.90)):
            raise FitError("无法修复初始 UV 折叠")
    for _ in range(1400 if reference is not None else 375):
        val=orientation*area2(x[tri])
        bad=val<floor
        if not np.any(bad): break
        ix=tri[bad];a,b,d=x[ix].transpose(1,0,2)
        g=np.stack((b-d,d-a,a-b),axis=1)[:,:,[1,0]]*np.array([orientation,-orientation])
        g*=adjustable[ix][...,None]
        scale=(floor[bad]-val[bad])/np.maximum(np.sum(g*g,axis=(1,2)),1e-16)
        ids=ix.ravel(); count=np.bincount(ids,minlength=len(x))
        scatter=(g*scale[:,None,None]).reshape(-1,2)
        v=np.column_stack([np.bincount(ids,col,minlength=len(x)) for col in scatter.T])
        x+=1.30*v/np.maximum(1,count)[:,None]
        if np.linalg.norm(x-orig,axis=1).max()>max_move:raise FitError("局部保形修复超过允许范围")
    if np.any(orientation*area2(x[tri])<floor*.90):raise FitError("无法修复初始 UV 折叠")
    return x*width+cen


def _initial_rebuild_candidates(seeds, fit0, eye, guides, check, rank):
    first, fallback, reasons = [], [], []
    keys = ("eye_l", "eye_r", "nose", "upper")
    ref = [np.mean(list(guides[k].values()), axis=0) for k in keys]
    for name, raw in seeds:
        try:
            zz = initial_similarity(raw, fit0)
            es = [np.mean(zz[list(guides[k])], axis=0) for k in keys]
            if (es[0][0]-es[1][0])*(ref[0][0]-ref[1][0]) <= 0:
                raise FitError("左右眼眶方向不符")
            if (es[2][1]-es[3][1])*(ref[2][1]-ref[3][1]) <= 0:
                raise FitError("鼻尖和上唇的上下方向不符")
            check(zz)
            fallback.append((rank(zz), name+"（保留初始形状）", zz))
            af, ae = fit_affine(zz, fit0), fit_affine(zz, eye)
            for mix in (.20,.55,.88):
                try:
                    a = af*(1-mix)+ae*mix
                    check(a)
                    first.append((rank(a), name, a))
                except FitError as exc:
                    reasons.append(f"{name}：{exc}")
        except FitError as exc:
            reasons.append(f"{name}：{exc}")
    if first or fallback:
        return first or fallback
    detail = "；".join(dict.fromkeys(reasons)) or "各展开方式都产生了翻面、退化或没有可用结果"
    raise FitError("UV 初始展开未通过：" + detail)


def _rebuild_face_uv(rv,rt,uv,rm,tv,tt,tm,ra,ta,seeds,strength,radius,shape,symmetry,align_chin=True, *, staged=True, semantic_lips=True):
    r=canonical(rv,ra); p=canonical(tv,ta)
    if quality(rt,uv)!=(0,0):raise FitError("模板 UV 有翻面或退化。")
    guides,boundaries=feature_targets(r,rt,uv,rm,p,tt,tm,smooth_lips=False,semantic_lips=semantic_lips)
    rim=guides["rim"]; eye={i:y for k in ("eye_l","eye_r","upper","lower","nose") for i,y in guides[k].items()}
    fit0={**rim,**guides["eye_l"],**guides["eye_r"]}
    center=float((np.mean(list(guides["eye_l"].values()),axis=0)[0]+np.mean(list(guides["eye_r"].values()),axis=0)[0])*.5)
    weight={"rim":1.1,"nose":1.2,"eye_l":1.35,"eye_r":1.35}
    reference_rings=soft_rings(r,soft_topology(rt,len(r)),rm)[0]
    eye_targets={}
    for k in ("eye_l","eye_r"):
        ix=np.asarray(list(guides[k]),int)
        y=np.asarray(list(guides[k].values()))
        true=uv[reference_rings[k]]
        lo=true.min(0); hi=true.max(0)
        eye_targets[k]=(ix,y,lo,hi)
    def eyesize_chart(x):
        out={}
        for k,(ids,dst,lo,hi) in eye_targets.items():
            g=x[ids]
            # Preserve residual contour character but match the template
            # centre and anisotropic width/height separately.
            w=lo+(g-g.min(0))*(hi-lo)/np.maximum(np.ptp(g,axis=0),1e-9)
            w=w*(.63-.27*shape)+dst*(.37+.27*shape)
            w=lo+(w-w.min(0))*(hi-lo)/np.maximum(np.ptp(w,axis=0),1e-9)
            out.update(zip(ids,w))
        return out
    def rank(x):
        e=feature_errors(x,guides)
        a=sum(v*weight.get(k,1) for k,v in e.items())
        for k,(ids,_,lo,hi) in eye_targets.items():
            a+=3.25*np.linalg.norm(np.ptp(x[ids],axis=0)-(hi-lo))
        return a
    def check(x):
        s=x.astype(np.float32).astype(float)
        if quality(tt,s)!=(0,0):raise FitError("重建 UV 有翻面或退化")
        audit_boundary({str(i):q for i,q in enumerate(boundaries)},s)
    first = _initial_rebuild_candidates(seeds, fit0, eye, guides, check, rank)
    first.sort(key=lambda x:x[0]); best=first[0]
    # Initialise a topology-valid template-shaped chart. All ranks refer to
    # this repaired chart rather than the legacy UV or temporary unwrap.
    for _, name, a in first[:5]:
        orientation=1 if np.median(area2(a[tt]))>=0 else -1
        for edge_gain in (.82,.58,.35):
            pins={}
            for k,d in guides.items():
                ids=np.asarray(list(d),int); y=np.asarray(list(d.values())); delta=y-a[ids]
                mu=delta.mean(0)
                detail=(.76 if k=="rim" else .68+.25*shape)
                pins.update(zip(ids,a[ids]+(mu+detail*(delta-mu))*(edge_gain if k=="rim" else .86)))
            pins.update(eyesize_chart(a))
            try:
                z=solve_dirichlet(tt,a,pins,p)
                if symmetry>0:
                    proposed=z+balance_mirror(p,z,np.zeros_like(z),symmetry,center)
                    try:
                        candidate=repair_chart(proposed,tt,orientation)
                        check(candidate); z=candidate
                    except FitError:pass
                z=repair_chart(z,tt,orientation)
                check(z)
                w=rank(z)
                if w<best[0]:best=(w,name,z)
            except FitError:continue
    _, name, base=best
    # The perimeter and lip stay fixed while eye size is matched. Pin motion
    # spreads through mesh connectivity; no global uniform scaling.
    still={i:base[i] for k,d in guides.items() if k not in ("eye_l","eye_r") for i in d}
    wanted=eyesize_chart(base)
    for gain in (1.,.94,.82,.66):
        try:
            fixed={**still,**{i:base[i]+gain*(y-base[i]) for i,y in wanted.items()}}
            b=solve_dirichlet(tt,base,fixed,p)
            ori=1 if np.median(area2(base[tt]))>=0 else -1
            b=repair_chart(b,tt,ori,max_move=.023)
            check(b)
            if rank(b)<rank(base):base=b
        except FitError:continue
    # Advance rings together from a valid chart. A failed full-size jump
    # must not discard smaller safe improvements. Pin the moved contours and
    # relax the mesh between them before checking the saved float precision.
    if staged and strength>0:
        ori=1 if np.median(area2(base[tt]))>=0 else -1
        anchors=sharp_corners(boundaries,base)
        limit=float(np.clip(strength,0,1))
        smooth,_=feature_targets(r,rt,uv,rm,p,tt,tm,smooth_lips=True,semantic_lips=semantic_lips)
        def refine(start, goals):
            x=start
            for gain in (1.,.65,.4,.23,.12,.06,.03):
                try:
                    pins={i:x[i]+gain*limit*(y-x[i]) for i,y in goals.items()}
                    z=solve_dirichlet(tt,x,pins,p)
                    if quality(tt,z)!=(0,0):
                        z=repair_chart(z,tt,ori,max_move=.035,pins=pins,reference=x)
                    check(z);audit_sharp(z,anchors)
                    if rank(z)<rank(x):return z
                except FitError:continue
            return x
        combined={i:y for d in smooth.values() for i,y in d.items()}
        boundary_ids=set(np.concatenate(boundaries).tolist())
        for i in boundary_ids:
            if i not in combined:combined[i]=base[i]
        for _ in range(5):
            prev=base
            weighted={i:base[i]+(.82 if i in rim else 1.)*(y-base[i]) for i,y in combined.items()}
            base=refine(base,weighted)
            fix={i:base[i] for i in combined}
            base=refine(base,{**fix,**eyesize_chart(base)})
            if base is prev:break

        def misses(x):
            err=feature_errors(x,smooth)
            dim=max(float(np.max(abs(np.ptp(x[ids],axis=0)/(hi-lo)-1)))
                    for ids,_,lo,hi in eye_targets.values())
            return err,dim

        # Work in separate neighbourhoods once a shared step stalls. E.g.
        # an eye/lip fold cannot get in the way of a safe outline adjustment.
        for _ in range(4):
            previous=base
            for names,gate in ((("rim",),12.),(("nose",),4.),
                               (("upper","lower"),4.),
                               (("eye_l","eye_r","brow_l","brow_r"),4.)):
                err,dim=misses(base)
                eye_step=names[0]=="eye_l"
                if max(err.get(k,0.) for k in names)*4096<=gate and (not eye_step or dim<=.05):
                    continue
                targets={i:y for k in names for i,y in smooth.get(k,{}).items()}
                if eye_step:targets.update(eyesize_chart(base))
                if names==("rim",):
                    # Keep some of the target model's local silhouette.
                    targets={i:base[i]+.82*(y-base[i]) for i,y in targets.items()}
                fixed={i:base[i] for i in combined}
                base=refine(base,{**fixed,**targets})
            if base is previous:break
    order=prepare_order(base); corner=sharp_corners(boundaries,base)
    fs=[]
    for k,d in guides.items():
        ix=np.asarray(list(d),int); v=np.asarray(list(d.values()))-base[ix]
        mid=v.mean(0)
        fs.append((ix,mid+max(.25,shape)*(v-mid),6. if k!="nose" else 9.,.85 if k=="rim" else 1.))
    motion=_proportional_motion(base,fs,radius)
    balanced=balance_mirror(p,base,motion,symmetry,center)
    base_area=abs(area2(base[tt]))
    result=base; gained=0
    for f in (1,.75,.50,.25,.125,.0625):
        trial=project_order(base+strength*f*balanced,order).astype(np.float32).astype(float)
        try:
            check(trial);audit_order(trial,order);audit_sharp(trial,corner)
            if np.any(abs(area2(trial[tt]))<.35*base_area):continue
            if rank(trial)<rank(result):result=trial;gained=strength*f
        except FitError:pass
    # Keep pre-existing features from this solve exactly: re-fit the
    # lips only, with every vertex outside the oral zone pinned.
    final_guides,_=feature_targets(r,rt,uv,rm,p,tt,tm,smooth_lips=True,semantic_lips=semantic_lips)
    lips={**final_guides["upper"],**final_guides["lower"]}
    li=np.asarray(list(lips),int)
    tgt=np.asarray(list(lips.values()))
    mid=p[li].mean(0)
    near=(abs(p[:,0]-mid[0])<max(.14,np.ptp(p[li,0])*1.17)) & (abs(p[:,1]-mid[1])<.13) & (p[:,2]>mid[2]-.11)
    holds={i:result[i] for i in np.flatnonzero(~near)}
    holds.update({i:result[i] for k,d in guides.items() if k not in ("upper","lower") for i in d})
    ori=1 if np.median(area2(result[tt]))>=0 else -1
    for gain in (1.,.94,.82,.65):
        try:
            pins={**holds,**{i:result[i]+gain*(y-result[i]) for i,y in lips.items()}}
            z=solve_dirichlet(tt,result,pins,p)
            z=repair_chart(z,tt,ori,max_move=.055,pins=pins,reference=result)
            check(z)
            if np.linalg.norm(z[li]-tgt)<np.linalg.norm(result[li]-tgt):result=z
            if gain==1.:break
        except FitError:continue
    chin_report={}
    if align_chin:
        from . import chin
        try:
            rni=next(iter(guides["nose"]))
            t_rings=soft_rings(p,boundaries,tm)[0]
            ri=nose(r,reference_rings,rm)
            reference_chain=chin.trace(r,rt,reference_rings,ri,rm.get("chin"))
            chain=chin.trace(p,tt,t_rings,rni,tm.get("chin"))
            ru=chin.parameter(r,reference_chain)
            pu=chin.parameter(p,chain)
            desired=np.column_stack([np.interp(pu,ru,uv[reference_chain,i]) for i in range(2)])
            delta=desired-result[chain]
            rms=lambda a:float(np.linalg.norm(a[chain]-desired)/np.sqrt(len(chain)))
            before=rms(result)
            initial=result.copy()
            # Both other face features and the old perimeter are pinned for
            # this pass, so a lower-face change cannot alter the cut or lips.
            holds={i:initial[i] for k,d in final_guides.items() for i in d}
            free_min=min(p[chain,1])-.075
            free_max=max(p[chain,1])+.09
            allowed=(p[:,1]>free_min)&(p[:,1]<free_max)&(abs(p[:,0]-p[rni,0])<np.ptp(p[chain,0])*.79)&(p[:,2]>min(p[chain,2])-.115)
            holds.update({i:initial[i] for i in np.flatnonzero(~allowed)})
            orient=1 if np.median(area2(initial[tt]))>=0 else -1
            fixed=set(holds)
            # An optional marked curve can touch an older locked anchor:
            # don't move that point or create an unannounced collision.
            for gain in (1.,.94,.82,.67,.5,.25,.125,.0625):
                try:
                    pins={**holds,**{i:initial[i]+gain*d for i,d in zip(chain,delta) if i not in fixed}}
                    z=solve_dirichlet(tt,initial,pins,p)
                    z=repair_chart(z,tt,orient,max_move=.045,pins=pins,reference=initial)
                    check(z)
                    if rms(z)<rms(result):result=z
                    if rms(result)<=before*.035:break
                except FitError:continue
            chin_report=dict(chin_chain=chain.tolist(),chin_guide=desired.tolist(),
                             chin_before=before,chin_after=rms(result),
                             chin_method="手动" if "chin" in tm else "自动")
            if before>1e-8 and rms(result)>before*.97:
                chin_report["chin_warning"]="已找到下颌弧，但当前形状只能保形，未继续拉动"
        except chin.ChinError as e:
            chin_report["chin_warning"]=str(e)
    er=feature_errors(result,final_guides)
    ratios={k:(np.ptp(result[ids],axis=0)/(hi-lo)).tolist() for k,(ids,_,lo,hi) in eye_targets.items()}
    return result, dict(**chin_report,eye_ratios=ratios,rings={k:len(d) for k,d in guides.items() if k in LABELS and k!="nose"},
                       nose_target=next(iter(guides["nose"])), strength=gained,
                       sharp=len(corner[0]),lip_band=False,fit_errors=er,method=name,
                       _seed=base,_guides=guides,_bounds=boundaries)

def alignment_screen(q, align_chin):
    """Diagnostic dimensions are evaluated at a 4096px reference atlas."""
    errors=q["fit_errors"]
    return np.array([
        max(abs(r-1.) for e in q["eye_ratios"].values() for r in e)/.05,
        errors["rim"]*4096/12.,
        errors["nose"]*4096/4.,
        max(errors["upper"],errors["lower"])*4096/4.,
        q.get("chin_after",float("inf"))*4096/4. if align_chin else 0.,
    ])


def rebuild_face_uv(rv,rt,u,rm,tv,tt,tm,ra,ta,seeds,strength,radius,shape,symmetry,align_chin=True):
    args=(rv,rt,u,rm,tv,tt,tm,ra,ta,seeds,strength,radius,shape,symmetry,align_chin)
    x,q=_rebuild_face_uv(*args)
    screen=alignment_screen(q,align_chin)
    if strength>0 and np.any(screen>1.):
        # Preserve a successful legacy mapping when stronger fitting hurts a
        # sensitive area. Prefer the staged result in ties, unless it has
        # made the worst error larger than the legacy result.
        try:
            y,legacy=_rebuild_face_uv(*args,staged=False)
        except FitError:pass
        else:
            old=alignment_screen(legacy,align_chin)
            if (np.sum(old>1.),max(old))<(np.sum(screen>1.),max(screen)):
                x,q,screen=y,legacy,old
    # Do not trade an out-of-spec eye shape for a lower lip error.
    # Probe the former guides only where the landmark assignments differ.
    if strength>0 and screen[0]>1.:
        r,p=canonical(rv,ra),canonical(tv,ta)
        new_g,_=feature_targets(r,rt,u,rm,p,tt,tm)
        try:old_g,_=feature_targets(r,rt,u,rm,p,tt,tm,semantic_lips=False)
        except FitError:old_g=new_g
        def diff(a,b):
            return a.keys()!=b.keys() or any(not np.array_equal(a[i],b[i]) for i in a)
        if any(diff(new_g[k],old_g[k]) for k in ("upper","lower")):
            for staged in (True,False):
                try:
                    y,legacy=_rebuild_face_uv(*args,staged=staged,semantic_lips=False)
                    legacy["fit_errors"].update(feature_errors(y,new_g))
                    old=alignment_screen(legacy,align_chin)
                    if old[0]<=1. and all(old[i]<=max(screen[i],1.) for i in (1,2,4)):
                        x,q,screen=y,legacy,old
                        q["lip_eye_guard"]=True
                        break
                except FitError:continue
    q["fit_warning"]="、".join(k for k,v in zip(("眼眶","外轮廓","鼻尖","唇缘","下颌弧"),screen) if v>1.)
    return x,q
