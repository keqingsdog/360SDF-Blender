import bpy
import numpy as np
from mathutils.kdtree import KDTree
from . import core, cut

def weld(v,distance,protected=()):
    tree=KDTree(len(v))
    for i,p in enumerate(v):tree.insert(p,i)
    tree.balance()
    parent=np.arange(len(v),dtype=int)
    def root(i):
        while i!=parent[i]:
            parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,p in enumerate(v):
        for _,j,_ in tree.find_range(p,distance):
            if j>=i or i in protected or j in protected:continue
            a,b=root(i),root(j)
            if a!=b:parent[max(a,b)]=min(a,b)
    groups=np.asarray([root(i) for i in range(len(v))])
    return groups, int(len(v)-len(np.unique(groups)))

def triangulate(v,fs):
    m=bpy.data.meshes.new('_SDF_validate')
    try:
        m.from_pydata(v.tolist(),[],fs);m.update();m.calc_loop_triangles()
        return np.asarray([t.vertices[:] for t in m.loop_triangles],int).reshape(-1,3)
    finally:bpy.data.meshes.remove(m)

def face_vertex(mapping, polygon, vertex):
    return mapping.get((polygon,vertex),mapping[vertex])


def split_mouth_pinch(v,fs,t,polys,mapping,marks,axis):
    """Split only the two discontinuous face fans of a pinched mouth slit.

    Solver IDs are transient; polygon-corner correspondence lets the new
    UV have a seam on the original mesh without editing its topology.
    """
    p=core.canonical(v,axis)
    rings,_,_=core.soft_rings(p,core.soft_topology(t,len(v)),{})
    walk=rings.get("mouth")
    if walk is None:return v,fs,t,mapping,marks,0
    ids,count=np.unique(walk,return_counts=True)
    pins=ids[count>1]
    if len(pins)!=2 or np.max(count)!=2:return v,fs,t,mapping,marks,0
    from .mouth import boundary_lips
    if boundary_lips(p,walk) is None:return v,fs,t,mapping,marks,0
    out=[list(f) for f in fs]; vertices=list(v); corner=dict(mapping); additions={}
    for i in map(int,pins):
        around=[j for j,f in enumerate(fs) if i in f]
        adjacent={}
        for j in around:
            f=fs[j]; k=f.index(i)
            adjacent[j]={f[k-1],f[(k+1)%len(f)]}
        pending=set(around);fans=[]
        while pending:
            first=min(pending);pending.remove(first);fan=[first]
            for j in fan:
                other=[k for k in sorted(pending) if adjacent[j]&adjacent[k]]
                fan.extend(other);pending.difference_update(other)
            fans.append(fan)
        if len(fans)!=2:return v,fs,t,mapping,marks,0
        duplicate=len(vertices);vertices.append(v[i]);additions[i]=duplicate
        for j in fans[1]:
            k=fs[j].index(i);out[j][k]=duplicate
            pr=polys[j]
            for orig in pr.vertices:
                if mapping[orig]==i:corner[pr.index,orig]=duplicate
    vv=np.asarray(vertices); ff=[tuple(f) for f in out]
    tt=triangulate(vv,ff)
    nr,_,_=core.soft_rings(core.canonical(vv,axis),core.soft_topology(tt,len(vv)),{})
    nw=nr.get("mouth",())
    if (len(nw)!=len(walk) or len(set(nw))!=len(nw) or
        len(tt)!=len(t) or not np.array_equal(vv[tt],v[t]) or
        not all(np.array_equal(v[list(a)],vv[list(b)]) for a,b in zip(fs,ff))):
        return v,fs,t,mapping,marks,0
    mm=dict(marks)
    if "mouth" in mm:
        mm["mouth"]=sorted(set(mm["mouth"])|{additions[i] for i in mm["mouth"] if i in additions})
    return vv,ff,tt,corner,mm,len(additions)


def prepare(v, fs, polygons, marks, seq, axis, crop, inset, merge):
    # Reversible: welding is only in the solver mesh, correspondence is
    # retained per original loop. No original 3D vertex or UV is edited.
    p=core.canonical(v,axis)
    ident=np.arange(len(v))
    # Use full normalized face width, not scene units.
    axis_i=1 if axis.endswith('_X') else 0
    tol=merge*np.ptp(v[:,axis_i])
    # On already identifiable face patches protect the physical mouth
    # boundary from collapsing, including coincident but different banks.
    protected=set()
    if tol>0:
        try:
            raw=triangulate(v,fs)
            raw_rings,_,_=core.soft_rings(p,core.soft_topology(raw,len(v)),{})
            protected=set(raw_rings.get("mouth",()))
        except core.FitError:
            pass
    groups,_=weld(v,tol,protected) if tol>0 else (ident,0)
    def candidate(keep=None):
        all_faces=[];outpoly=[];skeys=set();included=set();deg=0
        for f,pr in zip(fs,polygons):
            if keep is not None and pr.index not in keep:continue
            ff=[]
            for i in f:
                j=int(groups[i])
                if not ff or ff[-1]!=j:ff.append(j)
            if len(ff)>1 and ff[0]==ff[-1]:ff.pop()
            if len(ff)<3:
                # A zero-area bridge can disappear during a genuine weld.
                deg+=1
                continue
            if len(set(ff))!=len(ff):raise core.FitError("合并距离过大，面内有重合点")
            key=tuple(sorted(ff))
            if key in skeys:
                # Duplicated polygons would overlap in final UV.
                raise core.FitError("合并后出现重复面，请先清理叠面")
            skeys.add(key);all_faces.append(ff);outpoly.append(pr);included.update(f)
        if not all_faces:raise core.FitError("前脸筛选范围过小")
        ids=np.unique(np.concatenate(all_faces));inv={int(j):i for i,j in enumerate(ids)}
        f2=[tuple(inv[j] for j in f) for f in all_faces];v2=v[ids]
        t2=triangulate(v2,f2)
        mapping={o:inv[int(groups[i])] for o,i in seq.items() if i in included}
        m2={}
        for k,vs in marks.items():
            if any(int(groups[i]) not in inv for i in vs):raise core.FitError("前脸筛选会裁掉已标记的特征")
            m2[k]=list(dict.fromkeys(inv[int(groups[i])] for i in vs)) if k=="chin" else sorted({inv[int(groups[i])] for i in vs})
        rings=core.soft_topology(t2,len(v2))
        core.soft_rings(core.canonical(v2,axis),rings,m2)
        return v2,f2,t2,outpoly,mapping,m2,dict(welded=len(included)-len(ids),removed=len(fs)-len(outpoly),deg=deg)
    try:
        full=candidate()
    except core.RimMarkError:
        raise
    except core.FitError as ex:
        raise core.FitError("无法确认脸区，请用“标记脸区”选出前脸和两侧面。 "+str(ex))
    def finish(row):
        v2,f2,t2,ps,mp,ms,stats=row
        v2,f2,t2,mp,ms,n=split_mouth_pinch(v2,f2,t2,ps,mp,ms,axis)
        stats["mouth_split"]=n
        return v2,f2,t2,ps,mp,ms,stats
    if not crop or "rim" in marks:return finish(full)
    sv,sf,st,sp,si,sm,_=full
    p2=core.canonical(sv,axis)
    loops=core.soft_topology(st,len(sv))
    rings,_,_=core.soft_rings(p2,loops,sm)
    nose=core.nose(p2,rings,sm)
    live,seams=cut.cut_neck(p2,sf,loops,rings,nose,inset)
    if not seams:return finish(full)
    result=candidate({sp[i].index for i in live})
    result[-1]["cut_path"]=[sv[np.asarray(path)].tolist() for path in seams]
    result[-1]["cut_edges"]=sum(len(x)-1 for x in seams)
    return finish(result)

def make_face_copy(context,src,v,fs,polygons,mapping,uv,output,cut_path,chin_chain=()):
    """An independent crop for UV painting and checking; leaves the rig alone."""
    name=src.name+" · SDF前脸"
    m=bpy.data.meshes.new(name)
    o=None
    try:
        m.from_pydata(v.tolist(),[],fs);m.update()
        for mat in src.data.materials:
            m.materials.append(mat)
        for p,old in zip(m.polygons,polygons):
            p.material_index=old.material_index;p.use_smooth=old.use_smooth
        for layer in src.data.uv_layers:
            l=m.uv_layers.new(name=layer.name,do_init=False)
            for p,old in zip(m.polygons,polygons):
                by_v={face_vertex(mapping,old.index,i):layer.data[k].uv[:] for k,i in zip(old.loop_indices,old.vertices)}
                for lid,j in zip(p.loop_indices,p.vertices):l.data[lid].uv=by_v[j]
        if cut_path:
            xyz={}
            for i,co in enumerate(v):xyz.setdefault(tuple(co),i)
            seams={cut.key(xyz[tuple(a)],xyz[tuple(b)]) for seg in cut_path
                   for a,b in zip(seg,seg[1:]) if tuple(a) in xyz and tuple(b) in xyz}
            for edge in m.edges:
                if cut.key(*edge.vertices) in seams:edge.use_seam=True
        m.uv_layers.active=m.uv_layers[output[0]]
        o=bpy.data.objects.new(name,m);context.collection.objects.link(o)
        o.matrix_world=src.matrix_world
        # Original remains the input and the artist can solo this preview.
        o.hide_set(True);o.hide_render=True
        if chin_chain:
            vg=o.vertex_groups.new(name="下颌转折线 · 识别结果")
            vg.add(list(chin_chain),1.0,"REPLACE")
        o["SDF_note"]="独立前脸副本，仅用于贴图或对照。原模型、原UV、骨骼和形态键未改。"
        return o
    except Exception:
        if o is not None:bpy.data.objects.remove(o,do_unlink=True)
        bpy.data.meshes.remove(m)
        raise
