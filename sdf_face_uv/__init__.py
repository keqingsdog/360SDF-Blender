bl_info = {
    "name": "360 SDF 脸部 UV 对齐 · PNG 精简版",
    "author": "shower1（蒦囸聣撊䴦）",
    "version": (0, 7, 17),
    "blender": (3, 6, 0),
    "location": "3D 视图 > N > SDF UV",
    "description": "跨拓扑对齐脸部轮廓、眼眶、唇缘与鼻尖，生成独立 SDF UV。插件与图集采用 GPL v3.0 开源许可；原模型版权归属 miHoYo（米哈游）。模型不在 GPL 授权范围内。",
    "category": "UV",
}

import bpy
import bpy.utils.previews
from pathlib import Path
import bmesh
import numpy as np
from bpy.props import (BoolProperty, EnumProperty, FloatProperty, PointerProperty,
                       StringProperty)
from . import core, clean, presets, chin, lad_assets, uv_job, lad_bind

AXES=[("NEG_Y","−Y（MMD 默认）","脸朝物体本地 −Y，头顶 +Z"),
      ("POS_Y","+Y","脸朝物体本地 +Y，头顶 +Z"),
      ("NEG_X","−X","脸朝物体本地 −X，头顶 +Z"),
      ("POS_X","+X","脸朝物体本地 +X，头顶 +Z"),
      ("POS_Z","+Z","脸朝物体本地 +Z，头顶 +Y"),
      ("NEG_Z","−Z","脸朝物体本地 −Z，头顶 +Y")]


def group_members(obj,name):
    vg=obj.vertex_groups.get(name)
    if vg is None:return None
    return {v.index for v in obj.data.vertices if any(x.group==vg.index and x.weight>.5 for x in v.groups)}


def geometry(obj, use_marks=True, use_rim=True):
    m=obj.data
    face=group_members(obj,"SDF_FACE") if use_marks else None
    faces=[p for p in m.polygons if face is None or all(i in face for i in p.vertices)]
    if not faces: raise core.FitError(f"{obj.name}：没有可用的脸皮面。")
    orig=sorted({i for p in faces for i in p.vertices})
    seq={i:k for k,i in enumerate(orig)}
    v=np.array([tuple(m.vertices[i].co) for i in orig],float)
    f=[tuple(seq[i] for i in p.vertices) for p in faces]
    poly={p.index for p in faces}
    m.calc_loop_triangles()
    tri=np.array([[seq[i] for i in t.vertices] for t in m.loop_triangles if t.polygon_index in poly],int)
    marks={}
    for key in ("nose","eye_l","eye_r","brow_l","brow_r","mouth","rim","chin"):
        tag="SDF_"+key.upper()
        ids=group_members(obj,tag) if (use_rim if key=="rim" else use_marks) else None
        if ids is not None:
            if not ids or not ids.issubset(seq):
                raise core.FitError(f"{obj.name}：{tag} 为空或含脸区外顶点。")
            if key=="chin":
                ordered=list(obj.get("SDF_chin_order",[]))
                if set(ordered)!=ids:raise core.FitError(f"{obj.name}：下颌转折线标注已失效，请重新选边。")
                marks[key]=[seq[i] for i in ordered]
            else:
                marks[key]=sorted(seq[i] for i in ids)
    return v,f,tri,faces,seq,marks,orig


def read_uv(mesh, name, face_list, seq, *, authored_roundoff=False):
    layer=mesh.uv_layers.get(name)
    if layer is None: raise core.FitError(f"找不到 UV 图层：{name}")
    # A template authored at 4096 px may have tiny per-corner discrepancies.
    # Average only values whose total spread is <= 1/16 of one atlas pixel.
    # The original face-corner UVs remain untouched.
    tolerance=(1.0/16.0)/4096.0 if authored_roundoff else 1e-6
    low=np.full((len(seq),2),np.inf)
    high=np.full((len(seq),2),-np.inf)
    total=np.zeros((len(seq),2))
    counts=np.zeros(len(seq),dtype=np.int32)
    for p in face_list:
        for lid,vid in zip(p.loop_indices,p.vertices):
            k=seq[vid]; u=np.asarray(tuple(layer.data[lid].uv),dtype=float)
            if not np.isfinite(u).all(): raise core.FitError(f"{name} 含无效 UV 坐标。")
            low[k]=np.minimum(low[k],u); high[k]=np.maximum(high[k],u)
            total[k]+=u; counts[k]+=1
    valid=counts>0
    if np.any((high[valid]-low[valid])>tolerance):
        raise core.FitError(f"{name} 在脸区内部有 UV 接缝；模板需单张连贯 UV 岛。")
    uv=np.full((len(seq),2),np.nan)
    uv[valid]=total[valid]/counts[valid,None]
    return uv


def unwrap_new(context,v,faces,method="CONFORMAL"):
    # Blender's conformal unwrap runs only on a disposable object; restore
    # selection and mode, never change source/target positions or topology.
    me=bpy.data.meshes.new("_SDF_TEMP_MESH")
    ob=bpy.data.objects.new("_SDF_TEMP_UNWRAP",me)
    layer=context.view_layer
    active=layer.objects.active
    selected=list(context.selected_objects)
    try:
        me.from_pydata(v.tolist(),[],faces);me.update()
        context.scene.collection.objects.link(ob)
        for o in selected:o.select_set(False)
        ob.select_set(True);layer.objects.active=ob
        me.uv_layers.new(name="seed")
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        result=bpy.ops.uv.unwrap(method=method,fill_holes=True,correct_aspect=False,margin=.001)
        bpy.ops.object.mode_set(mode="OBJECT")
        if "FINISHED" not in result:raise core.FitError("临时共形展开失败。")
        return read_uv(me,"seed",list(me.polygons),{i:i for i in range(len(v))})
    finally:
        if ob.mode=="EDIT":bpy.ops.object.mode_set(mode="OBJECT")
        bpy.data.objects.remove(ob,do_unlink=True)
        bpy.data.meshes.remove(me)
        for o in selected:o.select_set(True)
        layer.objects.active=active


def write_uv(target, faces, seq, output, name):
    m=target.data
    old=m.uv_layers.active
    old_id=old.name if old is not None else None
    face_ids=[p.index for p in faces]
    raw=None
    if old_id is not None:
        raw=np.empty(len(m.loops)*2,dtype=np.float32)
        m.uv_layers[old_id].uv.foreach_get("vector",raw)
    layer=m.uv_layers.new(name=name,do_init=False)
    if layer is None: raise core.FitError("无法创建 UV 层，可能已达到图层数量上限。")
    try:
        # Preserve original UV outside an optional regional face selection.
        if raw is not None:
            layer.uv.foreach_set("vector",raw)
        for pos in face_ids:
            p=m.polygons[pos]
            for l,i in zip(p.loop_indices,p.vertices):layer.data[l].uv=output[clean.face_vertex(seq,p.index,i)]
    except Exception:
        m.uv_layers.remove(layer)
        raise
    return layer


def mesh_only(self,obj):
    return obj and obj.type=="MESH"


class SDFUV_Settings(bpy.types.PropertyGroup):
    source_kind: EnumProperty(name="模板来源",items=[
        ("OBJECT","场景物体","从当前场景指定自定义脸网格")],default="OBJECT")
    body_preset: EnumProperty(name="体型预设",items=presets.SPECS,default="star")
    lad_light: PointerProperty(name="光向物体（必选）",type=bpy.types.Object,poll=lad_bind.scene_only)
    lad_rig: PointerProperty(name="骨架（可选）",type=bpy.types.Object,poll=lad_bind.rig_only)
    lad_head_bone: StringProperty(name="头骨（可选）",default="")
    advanced: BoolProperty(name="高级设置",default=False)
    show_diagnostics: BoolProperty(name="对齐诊断",default=False)
    last_ok: BoolProperty(default=False)
    sdf_use_builtin: BoolProperty(name="用预设内置图集",default=False)
    sdf_atlas: StringProperty(name="图集文件",subtype="FILE_PATH")
    sdf_format: EnumProperty(name="图集精度",items=lad_bind.ATLAS_FORMATS,default="PNG16")
    sdf_custom_threshold: BoolProperty(name="自定义二分阈值",default=False)
    sdf_threshold: FloatProperty(name="二分阈值",default=.5,precision=6)
    sdf_auto_preview: BoolProperty(name="自动贴膜",default=True)
    sdf_create_group: BoolProperty(name="生成 360SDF 节点组",default=True)
    sdf_make_vectors: BoolProperty(name="生成向量绑定节点组",default=False)
    sdf_light_axis: EnumProperty(name="光向本地轴",items=lad_bind.AXIS_ITEMS,default="NEG_Z")
    show_previews: BoolProperty(name="显示原始脸模和 UV",default=True)
    source: PointerProperty(name="模板脸",type=bpy.types.Object,poll=mesh_only)
    uv_name: StringProperty(name="模板 UV",default="UV1")
    source_axis: EnumProperty(name="模板朝向",items=AXES,default="NEG_Y")
    target_axis: EnumProperty(name="目标朝向",items=AXES,default="NEG_Y")
    output: StringProperty(name="输出 UV",default="SDF_Aligned")
    preview: BoolProperty(name="另建 ×9 检查层",description="围绕 UV 坐标 (0.5, 0.5) 放大 9 倍；不改实际 SDF 层",default=True)
    identify: EnumProperty(name="特征识别",items=[
        ("AUTO","全自动","不读取手动标记，自动识别"),
        ("MIXED","自动 + 手动修正","已标记的部位优先，其余自动识别"),
        ("MANUAL","手动标注","目标脸必须标记鼻尖、左右眼眶和唇缘；模板可自动识别")],default="AUTO")
    rim_mode: EnumProperty(name="外轮廓（独立）",items=[
        ("AUTO","自动找外边界","任何特征模式都自动检测外轮廓"),
        ("MARKED","使用已标记外轮廓","目标需已有准确闭合边界；整头模型请先标记脸区")],default="AUTO")
    align_chin: BoolProperty(name="对齐下颌转折线",description="找下巴底缘及左右连通的转折弧，不用裁切轮廓",default=True)
    crop: BoolProperty(name="沿拓扑排除后颈", default=False)
    inset: FloatProperty(name="切线起点深度", description="侧脸切线起点在眼眶后方的参考距离，不用平面裁剪",min=.25,max=.56,default=.36)
    face_copy: BoolProperty(name="另建已裁切、已合并前脸副本", description="额外生成前脸几何副本，供贴图检查；不继承骨骼或形态键",default=False)
    merge: FloatProperty(name="合并距离（相对脸宽）",min=0,max=.006,default=.00015,precision=5)
    seed_mode: EnumProperty(name="初始展开",items=[
        ("REBUILD","前脸清理后按模板重展","不读旧 UV；排除后侧、距离合并、拟合模板形状"),
        ("PRESERVE","优先保留目标 UV 结构","优先沿用当前可用的 UV；缺 UV 时才临时展开"),
        ("AUTO","自动重新展开","在临时网格上展开，不使用目标的现有 UV"),
        ("ROUND","平顺外轮廓","保留拓扑，使用圆顺外轮廓作为起点，适合颈部明显或外缘有深切口的脸"),
        ("ACTIVE","保留目标排布倾向","用目标当前连贯 UV 做起点；实际位置仍按模板对齐")],default="REBUILD")
    strength: FloatProperty(name="牵引强度",description="整体局部位移的大小；0 只做初始整体摆位",default=.76,min=0,max=1,subtype="FACTOR")
    radius: FloatProperty(name="衰减范围",description="以 UV 脸宽为单位；从特征向外平滑衰减至零",default=.46,min=.08,max=1.2)
    shape: FloatProperty(name="贴合形状",description="越低越保留目标眼眶和上下唇自身形状",default=.35,min=0,max=1,subtype="FACTOR")
    symmetry: FloatProperty(name="左右平衡",description="提升左右对称性；不复制、不合并两侧，也不越过保形约束",default=.55,min=0,max=1,subtype="FACTOR")
    last: StringProperty(name="上次结果",options={"SKIP_SAVE"})


MARKS=[("nose","鼻尖",""),("eye_l","左眼眶",""),("eye_r","右眼眶",""),("mouth","唇缘",""),("chin","下颌转折线",""),("rim","外轮廓",""),("face","脸区","")]

class SDFUV_OT_mark(bpy.types.Operator):
    bl_idname="sdf_uv.mark"
    bl_label="标记所选顶点"
    bl_options={"REGISTER","UNDO"}
    part: EnumProperty(items=MARKS)
    clear: BoolProperty(default=False)
    @classmethod
    def poll(cls, context):
        return context.mode=="EDIT_MESH" and context.edit_object is not None
    def execute(self, context):
        obj=context.edit_object
        bm=bmesh.from_edit_mesh(obj.data)
        bm.verts.index_update()
        selected=[v.index for v in bm.verts if v.select and not v.hide]
        if not self.clear and ((self.part=="nose" and len(selected)!=1) or (self.part!="nose" and len(selected)<3)):
            self.report({"ERROR"},"鼻尖需选 1 个顶点；其他部位至少选 3 个顶点。")
            return {"CANCELLED"}
        name="SDF_"+self.part.upper()
        vg=obj.vertex_groups.get(name)
        if self.clear:
            if vg is not None:
                # Empty old group would shadow AUTO; removing group clears it.
                bpy.ops.object.vertex_group_set_active(group=name)
                bpy.ops.object.vertex_group_remove(all=False)
            if self.part=="chin" and "SDF_chin_order" in obj:del obj["SDF_chin_order"]
            if self.part=="rim":context.scene.sdf_uv_settings.rim_mode="AUTO"
            return {"FINISHED"}
        if self.part=="chin":
            try:
                selected=chin.chain_from_edges([(e.verts[0].index,e.verts[1].index) for e in bm.edges if e.select and not e.hide])
            except chin.ChinError as e:
                self.report({"ERROR"},str(e));return {"CANCELLED"}
            obj["SDF_chin_order"]=selected
        if vg is None:vg=obj.vertex_groups.new(name=name)
        bm=bmesh.from_edit_mesh(obj.data)
        layer=bm.verts.layers.deform.verify();idx=vg.index
        bm.verts.ensure_lookup_table()
        for v in bm.verts:
            w=v[layer]
            if idx in w:del w[idx]
        for i in selected:bm.verts[i][layer][idx]=1.
        bmesh.update_edit_mesh(obj.data,loop_triangles=False,destructive=False)
        s=context.scene.sdf_uv_settings
        if self.part=="rim":s.rim_mode="MARKED"
        elif s.identify=="AUTO":s.identify="MIXED"
        self.report({"INFO"},"已标记 "+dict((k,t) for k,t,_ in MARKS)[self.part]+f"：{len(selected)} 个顶点")
        return {"FINISHED"}


class SDFUV_OT_align(uv_job.BackgroundModal,bpy.types.Operator):
    bl_idname="sdf_uv.align"
    bl_label="生成对齐 UV"
    bl_options={"REGISTER","UNDO"}

    @classmethod
    def poll(cls,context):
        return bool(context.object and context.object.type=="MESH" and context.mode=="OBJECT")

    def invoke(self,context,event):
        if bpy.app.background or not context.window:return self.execute(context)
        return self.start_job(context)

    def execute(self,context):
        s=context.scene.sdf_uv_settings
        target=context.object
        ref=s.source
        outname=s.output.strip()
        use_preset=s.source_kind=="PRESET"
        if not outname or not use_preset and (ref is None or ref==target or ref.data==target.data):
            self.report({"ERROR"},"请选择不同的模板和目标脸，并填写输出名。")
            return {"CANCELLED"}
        if target.data.library or target.data.users>1:
            self.report({"ERROR"},"目标网格为链接或多用户，请先使其成为本地单用户副本。")
            return {"CANCELLED"}
        created=[]
        made_face=None
        orig_active=target.data.uv_layers.active.name if target.data.uv_layers.active else None
        try:
            uv_job.stage(.22,"识别脸区与模板")
            rm_use=s.identify!="AUTO"
            if use_preset:
                preset=presets.load(s.body_preset)
                rv,rt,uv=preset["vertices"].astype(float),preset["tris"].astype(int),preset["uv_solve"].astype(float)
                rm={};ra="NEG_Y";source_label=presets.NAMES[s.body_preset]
            else:
                rv,rf,rt,rp,rs,rm,ri=geometry(ref,rm_use,s.rim_mode=="MARKED")
                uv=read_uv(ref.data,s.uv_name,rp,rs,authored_roundoff=True)
                ra=s.source_axis;source_label=ref.name
            tv,tf,tt,tp,ts,tm,ti=geometry(target,rm_use,s.rim_mode=="MARKED")
            if s.rim_mode=="MARKED" and "rim" not in tm:raise core.FitError("请标记目标外轮廓，或切回自动找外边界。")
            if s.identify=="MANUAL":
                missing=[label for k,label,_ in MARKS if k not in {"face","rim","chin"} and k not in tm]
                if missing:raise core.FitError("缺少手动标记："+ "、".join(missing))
            current=target.data.uv_layers.active
            # Refuse malformed surface before invoking Blender's unwrap.
            if s.seed_mode!="REBUILD":core.soft_topology(tt,len(tv))
            def solve(seed,keep_axes=False):
                uv_job.stage(.55,"拟合模板与脸部特征")
                return core.fit_soft(rv,rt,uv,rm,ra,tv,tt,seed,tm,s.target_axis,
                                     s.strength,s.radius,s.shape,s.symmetry,keep_axes)
            use_existing=s.seed_mode=="ACTIVE" or (s.seed_mode=="PRESERVE" and current is not None)
            uv_job.stage(.34,"准备 UV 初始展开")
            if s.seed_mode=="REBUILD":
                explicit_face=rm_use and target.vertex_groups.get("SDF_FACE") is not None
                tv,tf,tt,tp,ts,tm,pstats=clean.prepare(tv,tf,tp,tm,ts,s.target_axis,s.crop and not explicit_face,s.inset,s.merge)
                seeds=[]
                for method in ("CONFORMAL","ANGLE_BASED","MINIMUM_STRETCH","模板外形"):
                    try:
                        tmp=(core.convex_seed(tv,tt,s.target_axis) if method=="模板外形"
                             else unwrap_new(context,tv,tf,method))
                        if core.quality(tt,tmp)==(0,0):seeds.append((method,tmp))
                    except (RuntimeError,TypeError,core.FitError):continue
                uv_job.stage(.55,"拟合模板与脸部特征")
                result,q=core.rebuild_face_uv(rv,rt,uv,rm,tv,tt,tm,ra,s.target_axis,seeds,
                                              s.strength,s.radius,s.shape,s.symmetry,s.align_chin)
                q.update(pstats)
                # Scalar witness and exact original face IDs for Blender checks.
                q["nose_original"]=min(i for i,j in ts.items() if j==q["nose_target"])
            elif use_existing:
                if current is None:raise core.FitError("目标没有现有 UV，请用自动展开。")
                base=read_uv(target.data,current.name,tp,ts,authored_roundoff=True)
                base_q=core.quality(tt,base)
                corrected=core.seed_repair_ordered(base,tt)
                result,q=solve(corrected,True)
                core.audit_order(result,core.prepare_order(base))
                q["repaired"]=base_q[0]+base_q[1]
            elif s.seed_mode=="ROUND":
                result,q=solve(core.convex_seed(tv,tt,s.target_axis))
            else:
                errors=[]
                for method in ("CONFORMAL","ANGLE_BASED","ROUND"):
                    try:
                        seed=(core.convex_seed(tv,tt,s.target_axis) if method=="ROUND"
                              else unwrap_new(context,tv,tf,method))
                        result,q=solve(seed)
                        break
                    except core.FitError as failed:
                        errors.append(f"{method}：{failed}")
                else: raise core.FitError("初始展开未通过校验。" + " ".join(errors))
            uv_job.stage(.77,"验证拓扑并准备 UV")
            count=1+int(s.preview)
            if len(target.data.uv_layers)+count>8:
                raise core.FitError("UV 图层不足，请关闭 ×9 层或先腾出空位。")
            poly_ids=[p.index for p in tp]
            face_reacquire=lambda:[target.data.polygons[i] for i in poly_ids]
            created.append(write_uv(target,face_reacquire(),ts,result,outname).name)
            if s.preview:created.append(write_uv(target,face_reacquire(),ts,(result-.5)*9+.5,outname+"_x9").name)
            target.data.uv_layers.active=target.data.uv_layers[created[0]]
            target.data.update()
            if s.seed_mode=="REBUILD" and s.face_copy:
                made_face=clean.make_face_copy(context,target,tv,tf,face_reacquire(),ts,result,created,q.get("cut_path",[]),q.get("chin_chain",[]))
            details=" · ".join(f"{core.LABELS[k]} {v}" for k,v in q["rings"].items())
            s.last=f"{created[0]} · 鼻尖 {q.get('nose_original', ti[q['nose_target']])} · {details} · 局部微调 {q['strength']:.0%} · 全脸微调象限违规 0 · 尖角 {q['sharp']} · 翻面 0 · 退化 0"
            if s.seed_mode=="REBUILD":
                if q.get("cut_edges"):s.last+=f" · 拓扑切线 {q['cut_edges']} 条边"
                if q.get("mouth_split"):s.last+=f" · 副本拆开唇缝夹点 {q['mouth_split']} 个"
                s.last+=f" · 排除面 {q['removed']} · 合并点 {q['welded']} · 初始法 {q['method']}"
                s.last+=" · 眼眶宽×高（相对模板） "+"/".join("×".join(f"{x:.1%}" for x in q["eye_ratios"][k]) for k in ("eye_l","eye_r"))
                if q.get("chin_chain"):
                    s.last+=f" · 下颌弧{q['chin_method']} {len(q['chin_chain'])} 点，误差 {q['chin_before']*4096:.1f}→{q['chin_after']*4096:.1f}px"
                if q.get("chin_warning"):s.last+=" · 下颌弧："+q["chin_warning"]
                if q.get("fit_warning"):s.last+=" · 需复核："+q["fit_warning"]
                s.last+=" · RMS 像素（轮廓/左眼/右眼/上唇/下唇/鼻尖 @4096） "+"/".join(f"{q['fit_errors'][k]*4096:.1f}" for k in ("rim","eye_l","eye_r","upper","lower","nose"))
            if q.get("repaired"): s.last+=f" · 修复原 UV {q['repaired']} 处"
            if q["lip_band"]:s.last+=" · 唇带引导（不切网格）"
            print("[360 SDF UV]",source_label,"->",target.name,s.last)
            target["SDF_preset_tag"]=s.body_preset if use_preset else ""
            target["SDF_output_uv"]=created[0]
            target["SDF_faces"]=poly_ids
            target["SDF_face_poly_count"]=len(target.data.polygons)
            if made_face is not None:
                made_face["SDF_preset_tag"]=s.body_preset if use_preset else ""
                made_face["SDF_output_uv"]=created[0]
                made_face["SDF_faces"]=list(range(len(made_face.data.polygons)))
                made_face["SDF_face_poly_count"]=len(made_face.data.polygons)
            s.last_ok=True
            self.report({"INFO"},"完成。原 UV 保留，新增 "+created[0])
            return {"FINISHED"}
        except Exception as exc:
            if made_face is not None:
                mesh=made_face.data;bpy.data.objects.remove(made_face,do_unlink=True)
                bpy.data.meshes.remove(mesh)
            for layer in reversed(created):
                target.data.uv_layers.remove(target.data.uv_layers[layer])
            if orig_active is not None:target.data.uv_layers.active=target.data.uv_layers[orig_active]
            s.last=str(exc); s.last_ok=False; self.report({"ERROR"},str(exc))
            return {"CANCELLED"}


_icons=None

def preset_icon(tag, role):
    if _icons is None or tag not in presets.NAMES or role not in {"mesh","uv"}:
        return 0
    key=tag+"_"+role
    if key not in _icons:
        path=Path(__file__).parent/"preset_preview"/(key+".png")
        try:_icons.load(key,str(path),"IMAGE")
        except (RuntimeError,OSError):return 0
    return _icons[key].icon_id


def draw_preset_previews(layout, tag):
    for role,title in (("mesh","原始脸模 · 正面"),("uv","原始 UV1")):
        block=layout.box()
        block.label(text="丹恒 SDF 专用 UV · 示意" if tag=="danheng" and role=="uv" else title)
        icon=preset_icon(tag,role)
        if icon:
            row=block.row();row.alignment="CENTER"
            row.template_icon(icon_value=icon,scale=7.5)
        else:block.label(text="预览图未找到")


class SDFUV_PT_main(bpy.types.Panel):
    bl_label="360 SDF 脸部 UV"
    bl_space_type="VIEW_3D"
    bl_region_type="UI"
    bl_category="SDF UV"

    def draw(self,context):
        l=self.layout
        uv_job.panel(l,context)
        if uv_job.JOB is not None:
            l=l.column();l.active=False
        s=context.scene.sdf_uv_settings
        l.prop(s,"source_kind")
        if s.source_kind=="PRESET":
            l.prop(s,"body_preset")
            l.prop(s,"show_previews",toggle=True)
            if s.show_previews:draw_preset_previews(l,s.body_preset)
        else:
            l.prop(s,"source")
            if s.source:l.prop_search(s,"uv_name",s.source.data,"uv_layers",text="模板 UV")
            else:l.prop(s,"uv_name")
            l.prop(s,"source_axis")
        l.label(text="目标： "+(context.object.name if context.object else "未选择"))
        if context.mode=="EDIT_MESH":
            box=l.box();box.label(text="先选顶点，再点击标记；重标会替换旧点。")
            for k,label,_ in MARKS:
                row=box.row(align=True)
                row.operator("sdf_uv.mark",text="标记"+label).part=k
                op=row.operator("sdf_uv.mark",text="",icon="X");op.part=k;op.clear=True
            return
        row=l.row();row.operator_context="INVOKE_DEFAULT"
        row.operator("sdf_uv.align",icon="UV")
        l.prop(s,"advanced",icon="TRIA_DOWN" if s.advanced else "TRIA_RIGHT",emboss=False)
        if s.advanced:
            b=l.box()
            b.prop(s,"target_axis")
            b.prop(s,"identify");b.prop(s,"rim_mode");b.prop(s,"seed_mode")
            if s.seed_mode=="REBUILD":
                b.prop(s,"crop")
                if s.crop:b.prop(s,"inset")
                b.prop(s,"merge");b.prop(s,"face_copy");b.prop(s,"align_chin")
            for attr in ("strength","radius","shape","symmetry"):
                b.prop(s,attr,slider=True)
            b.prop(s,"output");b.prop(s,"preview")
        box=l.box()
        lad_bind.draw_sdf(box,s,context)
        if s.last:
            status = s.last.split(" · ")
            row=l.row()
            row.prop(s,"show_diagnostics",icon="TRIA_DOWN" if s.show_diagnostics else "TRIA_RIGHT",emboss=False)
            if s.last_ok:
                l.label(text="已生成 UV："+status[0],icon="CHECKMARK")
                for line in status:
                    if line.startswith("需复核："):l.label(text=line,icon="ERROR")
            else:
                l.label(text="有对齐记录，展开查看",icon="INFO")
            if s.show_diagnostics:
                box=l.box()
                for line in status:box.label(text=line)


CLASSES=(SDFUV_Settings,SDFUV_OT_mark,SDFUV_OT_align,lad_bind.SDFUV_OT_setup_lad,uv_job.SDFUV_OT_cancel_job,SDFUV_PT_main)
@bpy.app.handlers.persistent
def _sdf_uv_load_pre(_):
    uv_job.shutdown()


def register():
    bpy.types.WindowManager.sdf_uv_job_fraction=FloatProperty(min=0,max=1,subtype="FACTOR",options={"SKIP_SAVE"})
    if _sdf_uv_load_pre not in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.append(_sdf_uv_load_pre)
    global _icons
    if _icons is None:_icons=bpy.utils.previews.new()
    for cls in CLASSES:bpy.utils.register_class(cls)
    bpy.types.Scene.sdf_uv_settings=PointerProperty(type=SDFUV_Settings)
def unregister():
    uv_job.shutdown()
    if _sdf_uv_load_pre in bpy.app.handlers.load_pre:bpy.app.handlers.load_pre.remove(_sdf_uv_load_pre)
    if hasattr(bpy.types.WindowManager,"sdf_uv_job_fraction"):del bpy.types.WindowManager.sdf_uv_job_fraction
    global _icons
    if _icons is not None:bpy.utils.previews.remove(_icons);_icons=None
    del bpy.types.Scene.sdf_uv_settings
    for cls in reversed(CLASSES):bpy.utils.unregister_class(cls)
