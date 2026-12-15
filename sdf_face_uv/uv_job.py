"""Subprocess isolation for interactive UV fitting; only the editor process writes user data."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import bpy
import numpy as np

WORKER_DIR = None
JOB = None
MARKS=("SDF_FACE","SDF_RIM","SDF_NOSE","SDF_EYE_L","SDF_EYE_R","SDF_BROW_L","SDF_BROW_R","SDF_MOUTH","SDF_CHIN")
SETTINGS=("source_kind","body_preset","uv_name","source_axis","target_axis","output","preview",
          "identify","rim_mode","align_chin","crop","inset","face_copy","merge","seed_mode",
          "strength","radius","shape","symmetry")
PROPS=("SDF_output_uv","SDF_preset_tag","SDF_faces","SDF_face_poly_count")


def write_json(path, obj):
    temp=path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj,ensure_ascii=False,allow_nan=False),encoding="utf-8")
    os.replace(temp,path)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stage(value, name):
    if WORKER_DIR is not None:
        write_json(WORKER_DIR/"progress.json",[value,name])


def arr(c, n, dim, dtype, prop):
    a=np.empty((len(c),dim),dtype=dtype)
    c.foreach_get(prop,a.ravel())
    return a[:,0] if dim==1 else a


def snapshot(obj, uv_names):
    m=obj.data
    groups={}
    byidx={g.index:g.name for g in obj.vertex_groups if g.name in MARKS or g.name=="下颌转折线 · 识别结果"}
    if byidx:
        groups={name:[] for name in byidx.values()}
        for v in m.vertices:
            for g in v.groups:
                if g.group in byidx and g.weight>.5:groups[byidx[g.group]].append(v.index)
    meta={"groups":groups,"chin":list(obj.get("SDF_chin_order",[])),
          "uv_names":[n for n in uv_names if n in m.uv_layers],
          "active_uv":m.uv_layers.active.name if m.uv_layers.active else "",
          "mat_count":len(m.materials)}
    blob={"verts":arr(m.vertices,0,3,np.float32,"co"),"loops":arr(m.loops,0,1,np.int32,"vertex_index"),
          "starts":arr(m.polygons,0,1,np.int32,"loop_start"),"sizes":arr(m.polygons,0,1,np.int32,"loop_total"),
          "mat":arr(m.polygons,0,1,np.int32,"material_index"),"smooth":arr(m.polygons,0,1,np.bool_,"use_smooth")}
    for i,n in enumerate(meta["uv_names"]):
        blob[f"uv{i}"]=arr(m.uv_layers[n].uv,0,2,np.float32,"vector")
    return meta,blob


def fingerprint(meta, blob):
    h=hashlib.sha256(json.dumps(meta,sort_keys=True,ensure_ascii=False).encode())
    for k, v in sorted(blob.items()):
        h.update(k.encode());h.update(v.tobytes())
    return h.hexdigest()


def from_snapshot(context, name, meta, blob, materials=None):
    loops=blob["loops"];m=bpy.data.meshes.new(name);ob=None
    try:
        m.from_pydata(blob["verts"].tolist(),[],[loops[i:i+j].tolist() for i,j in zip(blob["starts"],blob["sizes"])])
        m.update()
        if materials is None:
            placeholder = bpy.data.materials.get("__SDF_worker_slot") or bpy.data.materials.new("__SDF_worker_slot")
            materials=[placeholder]*meta["mat_count"]
        for mat in materials:m.materials.append(mat)
        m.polygons.foreach_set("material_index",blob["mat"].ravel())
        m.polygons.foreach_set("use_smooth",blob["smooth"].ravel())
        for i,n in enumerate(meta["uv_names"]):
            layer=m.uv_layers.new(name=n,do_init=False)
            layer.uv.foreach_set("vector",blob[f"uv{i}"].ravel())
        if meta["active_uv"] and meta["active_uv"] in m.uv_layers:m.uv_layers.active=m.uv_layers[meta["active_uv"]]
        ob=bpy.data.objects.new(name,m);context.collection.objects.link(ob)
        for n,ids in meta["groups"].items():
            vg=ob.vertex_groups.new(name=n)
            if ids:vg.add(ids,1.0,"REPLACE")
        if meta["chin"]:ob["SDF_chin_order"]=meta["chin"]
        return ob
    except Exception:
        if ob:bpy.data.objects.remove(ob,do_unlink=True)
        bpy.data.meshes.remove(m)
        raise


def read_object(context, name, root, base):
    with np.load(root/(base+".npz"),allow_pickle=False) as b:
        return from_snapshot(context,name,read_json(root/(base+".json")),b)


def live_names(obj, source_uv=None):
    return [source_uv] if source_uv is not None else [u.name for u in obj.data.uv_layers]


def worker(root):
    global WORKER_DIR
    WORKER_DIR=root
    context=bpy.context
    p=read_json(root/"settings.json")
    s=context.scene.sdf_uv_settings
    for k,v in p["settings"].items():setattr(s,k,v)
    stage(.13,"读取脸部数据")
    obj=read_object(context,"脸部计算副本",root,"target")
    original_layers=set(obj.data.uv_layers.keys())
    if p["source"]:s.source=read_object(context,"参考模板计算副本",root,"source")
    for o in context.selected_objects:o.select_set(False)
    context.view_layer.objects.active=obj;obj.select_set(True)
    before=set(bpy.data.objects.keys())
    status=bpy.ops.sdf_uv.align("EXEC_DEFAULT")
    if "FINISHED" not in status:raise RuntimeError(s.last or "UV 计算未通过。")
    stage(.87,"验证计算结果")
    layers=[u.name for u in obj.data.uv_layers if u.name not in original_layers]
    props={k:(list(obj[k]) if k=="SDF_faces" else obj[k]) for k in PROPS if k in obj}
    if not layers or props.get("SDF_output_uv") not in layers:raise RuntimeError("后台未生成完整 UV。")
    np.savez(root/"uv.npz",**{f"uv{i}":arr(obj.data.uv_layers[n].uv,0,2,np.float32,"vector") for i,n in enumerate(layers)})
    copy=next((o for o in bpy.data.objects if o.name not in before and o.type=="MESH" and o.get("SDF_note")),None)
    if copy:
        meta,blob=snapshot(copy,live_names(copy))
        meta["props"]={k:(list(copy[k]) if k=="SDF_faces" else copy[k]) for k in PROPS if k in copy}
        blob["seams"]=arr(copy.data.edges,0,1,np.bool_,"use_seam")
        blob["edges"]=arr(copy.data.edges,0,2,np.int32,"vertices")
        write_json(root/"copy.json",meta);np.savez(root/"copy.npz",**blob)
    write_json(root/"result.json",{"layers":layers,"props":props,"last":s.last,"copy":bool(copy)})


def binary_args(root):
    exe=bpy.app.binary_path
    # macOS launchers may need their normal bundle executable, which binary_path already points to.
    if not exe or not Path(exe).is_file():raise RuntimeError("找不到当前 Blender 可执行文件。")
    return [exe,"-b","--factory-startup","--disable-autoexec","-t","2","--python-exit-code","23",
            "--python",str(Path(__file__).with_name("uv_worker.py")),"--",str(root)]


def start(context,obj,settings,apply=False):
    global JOB
    if JOB is not None:raise RuntimeError("已有 UV 任务在运行。")
    if not obj or obj.type!="MESH":raise RuntimeError("请先选中脸部网格。")
    if obj.data.library or obj.data.users!=1:raise RuntimeError("请先把链接或共享网格设为本地单用户。")
    if not settings.output.strip():raise RuntimeError("请填写输出 UV 名称。")
    source=None
    if settings.source_kind=="OBJECT":
        source=settings.source
        if not source or source==obj or source.type!="MESH" or source.data==obj.data:
            raise RuntimeError("请选择不同的模板和目标脸。")
    root=Path(tempfile.mkdtemp(prefix="Blender-SDF-UV-"))
    proc=None
    try:
        target_names=live_names(obj)
        src_names=live_names(source,settings.uv_name) if source else None
        meta,blob=snapshot(obj,target_names)
        write_json(root/"target.json",meta);np.savez(root/"target.npz",**blob)
        expected=fingerprint(meta,blob)
        src_sig=None
        if source:
            m2,b2=snapshot(source,src_names)
            write_json(root/"source.json",m2);np.savez(root/"source.npz",**b2)
            src_sig=fingerprint(m2,b2)
        values={k:getattr(settings,k) for k in SETTINGS}
        sent=values.copy()
        if apply:
            sent["preview"]=False;sent["face_copy"]=False
            if obj.vertex_groups.get("SDF_FACE") and sent["identify"]=="AUTO":sent["identify"]="MIXED"
        write_json(root/"settings.json",{"source":bool(source),"settings":sent})
        write_json(root/"progress.json",[.07,"启动后台 Blender"])
        flags=subprocess.CREATE_NO_WINDOW if os.name=="nt" else 0
        env=dict(os.environ,OMP_NUM_THREADS="2",OPENBLAS_NUM_THREADS="2",
                 MKL_NUM_THREADS="2",NUMEXPR_NUM_THREADS="2",VECLIB_MAXIMUM_THREADS="2")
        env.update({k:str(root/d) for k,d in (("BLENDER_USER_CONFIG","cfg"),("BLENDER_USER_SCRIPTS","scripts"),("BLENDER_USER_DATAFILES","data"))})
        with (root/"worker.log").open("wb") as log:
            proc=subprocess.Popen(binary_args(root),stdin=subprocess.DEVNULL,stdout=log,stderr=log,env=env,creationflags=flags)
        JOB={"root":root,"proc":proc,"obj":obj,"data":obj.data,"scene":context.scene,"source":source,"src_names":src_names,
             "src_sig":src_sig,"expected":expected,"values":values,"started":time.monotonic(),
             "cancel":False,"apply":apply,"progress":.07,"label":"启动后台 Blender"}
        return JOB
    except Exception:
        if proc is not None and proc.poll() is None:proc.kill()
        shutil.rmtree(root,ignore_errors=True)
        raise


def destroy(job):
    global JOB
    if JOB is job:JOB=None
    proc=job["proc"]
    if proc.poll() is None:
        proc.kill()
        try:proc.wait(timeout=.15)
        except subprocess.TimeoutExpired:pass
    shutil.rmtree(job["root"],ignore_errors=True)


def shutdown():
    if JOB is not None:
        JOB["cancel"]=True
        destroy(JOB)


def validate_unchanged(job,context):
    obj=job["obj"];s=context.scene.sdf_uv_settings
    if context.scene!=job["scene"] or context.mode!="OBJECT" or context.object!=obj or obj.data!=job["data"]:
        raise RuntimeError("计算期间切换了场景、物体或编辑模式；结果未写入。")
    if obj.data.users!=1 or obj.data.library or fingerprint(*snapshot(obj,live_names(obj)))!=job["expected"]:
        raise RuntimeError("计算期间目标网格、UV 或脸区已变化；结果未写入。")
    if any(getattr(s,k)!=v for k,v in job["values"].items()):
        raise RuntimeError("计算期间修改了对齐设置；结果未写入。")
    source=job["source"]
    if source and (source!=s.source or fingerprint(*snapshot(source,job["src_names"]))!=job["src_sig"]):
        raise RuntimeError("计算期间修改了模板；结果未写入。")


def commit(job,context):
    validate_unchanged(job,context)
    obj=job["obj"]; m=obj.data;root=job["root"];s=context.scene.sdf_uv_settings
    r=read_json(root/"result.json")
    active=m.uv_layers.active.name if m.uv_layers.active else None
    old_props={k:(list(obj[k]) if k=="SDF_faces" else obj[k]) for k in PROPS if k in obj}
    prior_last,prior_ok=s.last,s.last_ok
    created=[];copy=None
    try:
        if len(m.uv_layers)+len(r["layers"])>8 or any(n in m.uv_layers for n in r["layers"]):
            raise RuntimeError("UV 层已变化或不足；结果未写入。")
        with np.load(root/"uv.npz",allow_pickle=False) as inputs:
            for i,n in enumerate(r["layers"]):
                data=inputs[f"uv{i}"]
                if data.shape!=(len(m.loops),2) or not np.isfinite(data).all():raise RuntimeError("后台 UV 数据无效。")
                layer=m.uv_layers.new(name=n,do_init=False);created.append(layer.name)
                if layer.name!=n:raise RuntimeError("UV 层名称冲突。")
                layer.uv.foreach_set("vector",data.ravel())
        m.uv_layers.active=m.uv_layers[r["props"]["SDF_output_uv"]]
        m.update()
        for k,v in r["props"].items():obj[k]=v
        if r["copy"]:
            meta=read_json(root/"copy.json")
            with np.load(root/"copy.npz",allow_pickle=False) as b:
                copy=from_snapshot(context,obj.name+" · SDF前脸",meta,b,list(m.materials))
                seams={tuple(sorted(e)) for e,f in zip(b["edges"].tolist(),b["seams"].tolist()) if f}
                for e in copy.data.edges:e.use_seam=tuple(sorted(e.vertices)) in seams
            for k,v in meta["props"].items():copy[k]=v
            copy.matrix_world=obj.matrix_world
            copy.hide_set(True);copy.hide_render=True
            copy["SDF_note"]="独立前脸副本，仅用于贴图或对照。原模型、原UV、骨骼和形态键未改。"
        s.last,s.last_ok=r["last"],True
        if job["apply"] and "FINISHED" not in bpy.ops.sdf_uv.setup_lad("EXEC_DEFAULT"):
            raise RuntimeError("UV 已算出，但套用未通过；没有保留这次的 UV 写入。")
        return r["props"]["SDF_output_uv"]
    except Exception:
        if copy:
            cm=copy.data;bpy.data.objects.remove(copy,do_unlink=True);bpy.data.meshes.remove(cm)
        for n in reversed(created):m.uv_layers.remove(m.uv_layers[n])
        if active:m.uv_layers.active=m.uv_layers[active]
        for k in PROPS:
            if k in old_props:obj[k]=old_props[k]
            elif k in obj:del obj[k]
        s.last,s.last_ok=prior_last,prior_ok
        raise


def redraw(context):
    for w in context.window_manager.windows:
        for a in w.screen.areas:
            if a.type=="VIEW_3D":a.tag_redraw()


def panel(layout,context):
    if JOB is None:return
    box=layout.box()
    row=box.row(align=True)
    if hasattr(row,"progress"):
        row.progress(factor=JOB["progress"],type="BAR",text=JOB["label"])
    else:
        bar=row.row();bar.enabled=False
        bar.prop(context.window_manager,"sdf_uv_job_fraction",text=JOB["label"],slider=True)
    row.operator("sdf_uv.cancel_job",text="",icon="X")


class SDFUV_OT_cancel_job(bpy.types.Operator):
    bl_idname="sdf_uv.cancel_job"
    bl_label="取消 UV 计算"
    def execute(self,context):
        if JOB is not None:JOB["cancel"]=True
        return {"FINISHED"}


class BackgroundModal:
    def start_job(self,context,apply=False):
        try:self._uv_job=start(context,context.object,context.scene.sdf_uv_settings,apply)
        except (RuntimeError,OSError,ValueError) as exc:
            self.report({"ERROR"},str(exc));return {"CANCELLED"}
        try:
            self._uv_timer=context.window_manager.event_timer_add(.12,window=context.window)
            context.window_manager.sdf_uv_job_fraction=self._uv_job["progress"]
            context.window_manager.modal_handler_add(self)
            redraw(context)
            return {"RUNNING_MODAL"}
        except Exception:
            destroy(self._uv_job);raise

    def modal(self,context,event):
        j=self._uv_job
        if j["cancel"] or event.type=="ESC" and event.value=="PRESS":
            self._finish(context); self.report({"INFO"},"已取消 UV 计算，未写入网格。");return {"CANCELLED"}
        if event.type!="TIMER":return {"PASS_THROUGH"}
        now=time.monotonic()
        if now-j.get("last_tick",0)<.08:return {"PASS_THROUGH"}
        j["last_tick"]=now
        try:
            if time.monotonic()-j["started"]>900:raise RuntimeError("UV 求解超过 15 分钟，已停止。")
            else:
                try:j["progress"],j["label"]=read_json(j["root"]/"progress.json")
                except (OSError,ValueError):pass
                context.window_manager.sdf_uv_job_fraction=j["progress"]
                redraw(context)
                code=j["proc"].poll()
                if code is None:return {"RUNNING_MODAL"}
                if code!=0 or not (j["root"]/"result.json").is_file():
                    err=j["root"]/"error.json"
                    raise RuntimeError(read_json(err) if err.is_file() else f"后台 Blender 未生成结果（退出码 {code}）。")
                j["progress"],j["label"]=.96,"写入 UV"
                if not j.get("write_pending"):
                    j["write_pending"]=True;redraw(context);return {"RUNNING_MODAL"}
                n=commit(j,context)
                self._finish(context);self.report({"INFO"},"已写入 "+n);return {"FINISHED"}
        except (RuntimeError,OSError,ValueError,KeyError,ReferenceError) as exc:
            self._finish(context)
            context.scene.sdf_uv_settings.last=str(exc);context.scene.sdf_uv_settings.last_ok=False
            self.report({"ERROR"},str(exc));return {"CANCELLED"}

    def _finish(self,context):
        if getattr(self,"_uv_timer",None) is not None:
            context.window_manager.event_timer_remove(self._uv_timer);self._uv_timer=None
        destroy(self._uv_job);redraw(context)

    def cancel(self,context):
        if getattr(self,"_uv_job",None):self._finish(context)


def requires_apply_worker(context):
    from . import lad_bind,lad_assets
    o=context.object;s=context.scene.sdf_uv_settings
    if not s.sdf_auto_preview or not o or o.type!="MESH" or not o.vertex_groups.get("SDF_FACE"):return False
    preset=s.body_preset if s.source_kind=="PRESET" else None
    if lad_bind.exact_preset(o,preset) is not None:return False
    if any(n and n in o.data.uv_layers for n in (o.get("SDF_output_uv"),o.get("SDF_lad_output_uv"),s.output,lad_assets.UV_DEFAULT,"Lad_SDF")):
        return False
    return bool(lad_assets.builtin_formats(preset) and s.sdf_use_builtin or s.sdf_atlas.strip())
