"""Optional Lad preview and object-driven vectors. No existing shader links are replaced."""
import bpy
from mathutils import Matrix, Vector
from bpy.props import BoolProperty, EnumProperty
from . import lad_assets, uv_job

AXES = {
    "NEG_Y": ((0, -1, 0), (0, 0, 1)), "POS_Y": ((0, 1, 0), (0, 0, 1)),
    "NEG_X": ((-1, 0, 0), (0, 0, 1)), "POS_X": ((1, 0, 0), (0, 0, 1)),
    "POS_Z": ((0, 0, 1), (0, 1, 0)), "NEG_Z": ((0, 0, -1), (0, 1, 0)),
}
LIGHT_AXES = {"NEG_Z": (0, 0, -1), "POS_Z": (0, 0, 1), "NEG_Y": (0, -1, 0),
              "POS_Y": (0, 1, 0), "NEG_X": (-1, 0, 0), "POS_X": (1, 0, 0)}


def face_centroid(obj, face_ids, depsgraph):
    evaluated = obj.evaluated_get(depsgraph)
    a, b = obj.data, evaluated.data
    use_evaluated = (len(a.vertices) == len(b.vertices) and
                     len(a.polygons) == len(b.polygons) and
                     all(tuple(a.polygons[i].vertices) == tuple(b.polygons[i].vertices) for i in face_ids))
    mesh = b if use_evaluated else a
    matrix = evaluated.matrix_world
    world_vertices = {i: matrix @ mesh.vertices[i].co
                      for k in face_ids for i in mesh.polygons[k].vertices}
    if not world_vertices:
        raise RuntimeError("脸部没有可用顶点。")
    mesh.calc_loop_triangles()
    center, area = Vector((0, 0, 0)), 0.0
    for t in mesh.loop_triangles:
        if t.polygon_index in face_ids:
            x,y,z = (world_vertices[i] for i in t.vertices)
            w = (y-x).cross(z-x).length / 2
            center += (x+y+z)*(w/3)
            area += w
    if area > 1e-16:
        center /= area
    else:
        center = sum(world_vertices.values(), Vector((0,0,0))) / len(world_vertices)
    size = max((v-center).length for v in world_vertices.values())
    return matrix.inverted_safe() @ center, max(0.002, size / 3)


def _drive_transform(sock, obj, channel):
    f = sock.driver_add("default_value")
    d = f.driver
    d.type = "AVERAGE"
    v = d.variables.new()
    v.name = "world_transform"
    v.type = "TRANSFORMS"
    t = v.targets[0]
    t.id = obj
    t.transform_type = channel
    t.transform_space = "WORLD_SPACE"
    if channel.startswith("ROT_"):
        t.rotation_mode = "XYZ"


def make_binding(context, obj, face_ids, light, face_axis, light_axis, rig=None, bone_name=""):
    center, size = face_centroid(obj, face_ids, context.evaluated_depsgraph_get())
    if bone_name and (rig is None or rig.type != "ARMATURE" or rig.pose.bones.get(bone_name) is None):
        raise RuntimeError("所选头骨不在当前骨架中，请重新选择或清空。")
    face_matrix = obj.evaluated_get(context.evaluated_depsgraph_get()).matrix_world.copy()
    front, up = map(Vector, AXES[face_axis])
    left = up.cross(front).normalized()
    group = bpy.data.node_groups.new(f"{obj.name} · SDF 向量绑定", "ShaderNodeTree")
    group.use_fake_user = True
    for socket_name in ("光源方向", "左", "前", "上"):
        if hasattr(group, "interface"):
            group.interface.new_socket(name=socket_name, in_out="OUTPUT", socket_type="NodeSocketVector")
        else:
            group.outputs.new("NodeSocketVector", socket_name)
    output = group.nodes.new("NodeGroupOutput")
    output.location = (650, 70)
    markers = []
    try:
        for role, offset in (("脸", Vector((0,0,0))), ("前", front*size), ("左", left*size)):
            ob = bpy.data.objects.new(f"{obj.name} · SDF {role}", None)
            markers.append(ob)
            context.collection.objects.link(ob)
            if bone_name:
                ob.parent = rig
                ob.parent_type = "BONE"
                ob.parent_bone = bone_name
                # Evaluate the bone-parent matrix before assigning world position.
                context.view_layer.update()
                ob.matrix_world = face_matrix @ Matrix.Translation(center + offset)
            else:
                ob.parent = obj
                ob.location = center + offset
            ob.empty_display_type = "PLAIN_AXES"
            ob.empty_display_size = size*0.3
            ob["sdf_reference"] = role
        def coords(name, source, loc, prefix):
            n = group.nodes.new("ShaderNodeCombineXYZ")
            n.label = name
            n.location = loc
            for ax in "XYZ":
                _drive_transform(n.inputs[ax], source, prefix+ax)
            return n.outputs[0]
        def vector(op, a, b, label, loc):
            n = group.nodes.new("ShaderNodeVectorMath")
            n.operation = op
            n.label = label
            n.location = loc
            group.links.new(a,n.inputs[0])
            if b is not None:
                group.links.new(b,n.inputs[1])
            return n.outputs[0]
        origin = coords("脸部几何中心（世界位置）",markers[0],(-770,0),"LOC_")
        front_world = coords("脸前方（世界位置）",markers[1],(-770,-220),"LOC_")
        left_world = coords("脸左方（世界位置）",markers[2],(-770,-440),"LOC_")
        forward_dir = vector("NORMALIZE",vector("SUBTRACT",front_world,origin,"前 − 脸",(-530,-210)),None,"前向",(-300,-210))
        left_dir = vector("NORMALIZE",vector("SUBTRACT",left_world,origin,"左 − 脸",(-530,-450)),None,"左向",(-300,-450))
        up_dir = vector("NORMALIZE",vector("CROSS_PRODUCT",forward_dir,left_dir,"前 × 左",(-60,-460)),None,"上向",(165,-460))
        light_rot = coords("光向物体的世界旋转",light,(-770,260),"ROT_")
        rotate = group.nodes.new("ShaderNodeVectorRotate")
        rotate.rotation_type = "EULER_XYZ"
        rotate.location = (-530,260)
        rotate.label = f"{light.name}：旋转物体本地轴"
        rotate.inputs["Vector"].default_value = LIGHT_AXES[light_axis]
        group.links.new(light_rot,rotate.inputs["Rotation"])
        light_dir = vector("NORMALIZE",rotate.outputs["Vector"],None,"光的传播方向",(-265,260))
        for name, vec in (("光源方向",light_dir),("左",left_dir),("前",forward_dir),("上",up_dir)):
            group.links.new(vec,output.inputs[name])
        group["sdf_direction_object"] = light.name
        group["sdf_face_object"] = obj.name
        group["sdf_head_bone"] = bone_name
        return group, markers
    except Exception:
        bpy.data.node_groups.remove(group)
        for ob in markers:
            bpy.data.objects.remove(ob,do_unlink=True)
        raise


def apply_preview(obj, face_ids, shader, binder=None):
    if obj.data.users != 1:
        raise RuntimeError("这份网格有共享副本；请先设为单用户，再自动贴膜。")
    material = bpy.data.materials.new(f"{obj.name} · SDF 贴膜预览")
    material.use_nodes = True
    tree = material.node_tree
    old_assignments = [(i, obj.data.polygons[i].material_index) for i in face_ids]
    slot = len(obj.data.materials)
    try:
        tree.nodes.clear()
        n = tree.nodes.new("ShaderNodeGroup")
        n.node_tree = shader
        n.location = (-200,80)
        if binder is not None:
            vectors = tree.nodes.new("ShaderNodeGroup")
            vectors.node_tree = binder
            vectors.location = (-435,80)
            for v in ("光源方向","左","前"):
                tree.links.new(vectors.outputs[v], n.inputs[v])
        else:
            for key, val in (("光源方向",(0,1,0)),("左",(1,0,0)),("前",(0,-1,0))):
                n.inputs[key].default_value = val
        e = tree.nodes.new("ShaderNodeEmission")
        e.location = (40,80)
        o = tree.nodes.new("ShaderNodeOutputMaterial")
        o.location = (255,80)
        tree.links.new(n.outputs["二分"],e.inputs["Color"])
        tree.links.new(e.outputs[0],o.inputs["Surface"])
        obj.data.materials.append(material)
        for i in face_ids:
            obj.data.polygons[i].material_index = slot
        return material
    except Exception:
        for i, prior in old_assignments:
            obj.data.polygons[i].material_index = prior
        if len(obj.data.materials) > slot and obj.data.materials[slot] == material:
            obj.data.materials.pop(index=slot)
        if not material.users:
            bpy.data.materials.remove(material)
        raise


def exact_preset(obj, preset):
    if not preset:return None
    from . import presets
    exact=presets.load(preset)
    mesh=obj.data
    if (len(mesh.vertices)==len(exact["vertices"]) and len(mesh.loops)==len(exact["face_indices"])
            and len(mesh.polygons)+1==len(exact["face_starts"])
            and all(loop.vertex_index==int(i) for loop,i in zip(mesh.loops,exact["face_indices"]))
            and all(p.loop_start==int(i) for p,i in zip(mesh.polygons,exact["face_starts"]))):
        return exact
    return None


def lad_region(obj, preset=None):
    if not obj or obj.type != "MESH":
        raise RuntimeError("先选中要贴膜的脸部网格。")
    recorded = obj.get("SDF_faces") if obj.get("SDF_face_poly_count")==len(obj.data.polygons) else None
    if recorded is None and obj.get("SDF_face_poly_count") is None:
        recorded = obj.get("SDF_lad_faces")
    if recorded is not None:
        try:
            face_ids = set(int(i) for i in recorded)
        except (ValueError, TypeError):
            raise RuntimeError("SDF 脸区记录无效，请重新对齐。")
        if face_ids and min(face_ids) >= 0 and max(face_ids) < len(obj.data.polygons):
            return face_ids
    if exact_preset(obj,preset) is not None:
        return set(range(len(obj.data.polygons)))
    marks = obj.vertex_groups.get("SDF_FACE")
    if marks is not None:
        members = {v.index for v in obj.data.vertices if any(g.group==marks.index and g.weight>.5 for g in v.groups)}
        face_ids = {p.index for p in obj.data.polygons if all(i in members for i in p.vertices)}
        if face_ids:
            return face_ids
    raise RuntimeError("当前网格不是所选预设的原脸，且没有脸区记录。选中独立脸网格后生成对齐 UV；若是整头或全身，请在编辑模式标记脸区。")


def in_scene(scene,obj):
    return obj is not None and scene is not None and scene.objects.get(obj.name)==obj


def scene_only(self,obj):
    return in_scene(self.id_data,obj)


def rig_only(self, obj):
    return scene_only(self,obj) and obj.type == "ARMATURE"


def resolve_rig(context):
    obj = context.object
    if obj and obj.type == "ARMATURE":
        return obj
    if obj and obj.type == "MESH":
        return obj.find_armature()
    return None


ATLAS_FORMATS = [
    ("PNG16","PNG16","归一化图集，默认阈值 32768/65535"),
] + ([("EXR","EXR（内存占用更高）","线性高精图集，带符号图集默认阈值为 0")] if "EXR" in lad_assets.FORMATS else [])
AXIS_ITEMS = [(i, i.replace("NEG_","−").replace("POS_","+"),"") for i in LIGHT_AXES]


def draw_sdf(box, s, context):
    box.label(text="360 SDF 贴膜与节点")
    box.prop(s,"sdf_auto_preview")
    box.prop(s,"sdf_create_group")
    box.prop(s,"sdf_make_vectors")
    if s.sdf_auto_preview or s.sdf_create_group:
        formats=lad_assets.builtin_formats(s.body_preset) if s.source_kind=="PRESET" else ()
        if formats:box.prop(s,"sdf_use_builtin")
        builtin=bool(formats and s.sdf_use_builtin)
        if not builtin:
            box.prop(s,"sdf_atlas")
            external_fmt=lad_assets.external_format(s.sdf_atlas)
            if external_fmt:
                threshold=lad_assets.FORMATS[external_fmt][1]
                label="EXR（内存占用更高）" if external_fmt=="EXR" else "PNG"
                box.label(text=f"{label} · 默认二分阈值 {threshold:.8g}")
            box.prop(s,"sdf_custom_threshold")
            if s.sdf_custom_threshold:box.prop(s,"sdf_threshold")
        if builtin and len(formats)==1:
            code=lad_assets.BUNDLES[s.body_preset]["code"]
            box.label(text=f"{code} 内置 PNG16")
        elif builtin and len(formats)>1:box.prop(s,"sdf_format")
    if s.sdf_make_vectors:
        box.prop(s,"lad_light",text="绑定灯光")
        box.prop(s,"sdf_light_axis")
        box.prop(s,"lad_rig",text="骨架（可选）")
        rig = s.lad_rig or resolve_rig(context)
        if rig:box.prop_search(s,"lad_head_bone",rig.data,"bones",text="头骨（可选）")
    row=box.row();row.operator_context="INVOKE_DEFAULT"
    row.operator("sdf_uv.setup_lad",icon="NODETREE")


def _atlas_path_ok(path):
    from pathlib import Path
    return Path(bpy.path.abspath(path)).is_file()


class SDFUV_OT_setup_lad(uv_job.BackgroundModal,bpy.types.Operator):
    bl_idname = "sdf_uv.setup_lad"
    bl_label = "套用 SDF"
    bl_description = "应用贴膜、节点和向量绑定；已识别的脸可自动补 SDF UV"
    bl_options = {"REGISTER", "UNDO"}

    @classmethod
    def poll(cls, context):
        return context.mode == "OBJECT"

    def invoke(self,context,event):
        s=context.scene.sdf_uv_settings
        if s.sdf_make_vectors and not in_scene(context.scene,s.lad_light):return self.execute(context)
        if not bpy.app.background and context.window and uv_job.requires_apply_worker(context):
            return self.start_job(context,apply=True)
        return self.execute(context)

    def execute(self, context):
        s = context.scene.sdf_uv_settings
        auto_preview,create_sdf,make_vectors = s.sdf_auto_preview,s.sdf_create_group,s.sdf_make_vectors
        preset=s.body_preset if s.source_kind=="PRESET" else None
        formats=lad_assets.builtin_formats(preset)
        builtin=bool(formats and s.sdf_use_builtin)
        fmt=(s.sdf_format if s.sdf_format in formats else formats[0]) if builtin else s.sdf_format
        external=None if builtin or not (auto_preview or create_sdf) else s.sdf_atlas.strip()
        if (auto_preview or create_sdf) and not (builtin or external):
            self.report({"ERROR"},"请先选与当前脸部 UV 对应的图集。")
            return {"CANCELLED"}
        if not (auto_preview or create_sdf or make_vectors):
            self.report({"INFO"},"没有选中任何操作。")
            return {"CANCELLED"}
        s = context.scene.sdf_uv_settings
        light = s.lad_light
        rig = s.lad_rig or resolve_rig(context)
        if make_vectors and not in_scene(context.scene,light):
            self.report({"ERROR"},"请先选择光向物体（可以是灯、空物体或其他物体）。")
            return {"CANCELLED"}
        obj = context.object
        uv_name = s.output.strip() or lad_assets.UV_DEFAULT
        group = binder = None
        markers = []
        snapshot = None
        try:
            face_ids = lad_region(obj,preset) if auto_preview or make_vectors else set()
            if auto_preview and obj.data.users!=1:
                raise RuntimeError("该网格为共享数据，请先设为单用户再贴膜。")
            if obj and obj.type=="MESH":
                recorded = obj.get("SDF_output_uv") or obj.get("SDF_lad_output_uv")
                uv_name = next((name for name in (recorded,uv_name,lad_assets.UV_DEFAULT,"Lad_SDF")
                                if isinstance(name,str) and name and obj.data.uv_layers.get(name) is not None),uv_name)
            previous=obj.get("SDF_preset_tag") if obj and obj.type=="MESH" else None
            if builtin and auto_preview and previous not in (None,preset):
                raise RuntimeError("当前 SDF UV 对应另一个预设。请先用当前体型重新对齐 UV。")
            if make_vectors and s.lad_head_bone.strip() and (not in_scene(context.scene,rig) or rig.type!="ARMATURE" or rig.pose.bones.get(s.lad_head_bone.strip()) is None):
                raise RuntimeError("所选头骨不在当前骨架中，请重新选择或清空。")
            if external and not lad_assets.external_format(external):
                raise RuntimeError("外部图集只支持 PNG 和 EXR。")
            if external and not _atlas_path_ok(external):
                raise RuntimeError("找不到所选图集。")
            if auto_preview and obj.data.uv_layers.get(uv_name) is None:
                if obj.data.library:
                    raise RuntimeError("链接网格不可修改。请先制作本地副本。")
                exact=exact_preset(obj,preset)
                if exact is None and obj.vertex_groups.get("SDF_FACE") is None:
                    raise RuntimeError("已有脸区记录，但应用 UV 已不存在。请重新生成对齐 UV。")
                attrs=("SDF_output_uv","SDF_preset_tag","SDF_faces","SDF_face_poly_count")
                snapshot=(set(obj.data.uv_layers.keys()),
                          obj.data.uv_layers.active.name if obj.data.uv_layers.active else None,
                          {k:(list(obj[k]) if k=="SDF_faces" else obj[k]) for k in attrs if k in obj},
                          attrs,s.last,s.last_ok)
                if exact is not None:
                    layer=obj.data.uv_layers.new(name=uv_name,do_init=False)
                    layer.uv.foreach_set("vector",exact["uv_loops"].flatten())
                    uv_name=layer.name
                    obj["SDF_output_uv"]=uv_name
                    obj["SDF_faces"]=sorted(face_ids)
                    obj["SDF_face_poly_count"]=len(obj.data.polygons)
                    obj["SDF_preset_tag"]=preset
                else:
                    old=s.face_copy,s.preview,s.identify
                    try:
                        s.face_copy=False;s.preview=False
                        if s.identify=="AUTO":s.identify="MIXED"
                        result=bpy.ops.sdf_uv.align("EXEC_DEFAULT")
                        if "FINISHED" not in result:
                            raise RuntimeError(s.last or "自动对齐未通过，请检查标记的脸区。")
                    finally:
                        s.face_copy,s.preview,s.identify=old
                    uv_name=obj["SDF_output_uv"]
                    face_ids=lad_region(obj,preset)
            if auto_preview or create_sdf:
                group = lad_assets.get_group(uv_name,fmt,external,s.sdf_threshold if external and s.sdf_custom_threshold else None,preset if builtin else "danheng")
            if make_vectors:
                binder,markers = make_binding(context,obj,face_ids,light,s.target_axis,s.sdf_light_axis,rig,s.lad_head_bone.strip())
            if auto_preview:
                apply_preview(obj,face_ids,group,binder)
            self.report({"INFO"},"已完成所选 SDF 操作；原材质节点未改。")
            return {"FINISHED"}
        except (RuntimeError,OSError,ValueError,KeyError) as e:
            if snapshot is not None:
                layers,active,props,attrs,last,last_ok=snapshot
                for layer in list(obj.data.uv_layers):
                    if layer.name not in layers:obj.data.uv_layers.remove(layer)
                if active:obj.data.uv_layers.active=obj.data.uv_layers.get(active)
                for k in attrs:
                    if k in props:obj[k]=props[k]
                    elif k in obj:del obj[k]
                s.last,s.last_ok=last,last_ok
            if binder:
                bpy.data.node_groups.remove(binder)
            for marker in markers:
                bpy.data.objects.remove(marker,do_unlink=True)
            self.report({"ERROR"},str(e))
            return {"CANCELLED"}
