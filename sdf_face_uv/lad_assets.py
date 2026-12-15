"""Load the bundled Lad shader without replacing any existing material."""
from pathlib import Path
import json

import bpy

ASSET_DIR = Path(__file__).parent / "assets" / "lad"
FORMATS = {
    "PNG16": ("Lad_SDF.png", 32768.0 / 65535.0, "归一化无符号 PNG16"),
    "EXR": ("Lad_SDF_高精.exr", 0.0, "带符号 EXR 定点；原始值除以 256 得到距离像素"),
}
LIBRARY = ASSET_DIR / "Lad_SDF_节点.blend"
GROUP_NAME = "360sdf(9*9)lad · 内置"
UV_DEFAULT = "SDF_Aligned"
MARKER = "lad_sdf_bundled_v2"


BUNDLES = json.loads((ASSET_DIR.parent / "bundled_atlases.json").read_text(encoding="utf-8"))
BUNDLES["danheng"] = {"code":"Lad","file":FORMATS["PNG16"][0]}


def builtin_formats(preset):
    if preset=="danheng":return tuple(fmt for fmt,(file,_,_) in FORMATS.items() if (ASSET_DIR / file).is_file())
    return ("PNG16",) if preset in BUNDLES else ()


def external_format(path):
    return {".png":"PNG16", ".exr":"EXR"}.get(Path(bpy.path.abspath(path)).suffix.lower())


def get_group(uv_name=UV_DEFAULT, fmt="PNG16", external=None, custom_threshold=None, preset="danheng"):
    uv_name = uv_name or UV_DEFAULT
    if external:
        fmt=external_format(external)
        if not fmt:
            raise RuntimeError("外部图集只支持 PNG 和 EXR。")
    file_name, threshold, unit = FORMATS[fmt]
    if external:
        atlas=Path(bpy.path.abspath(external)).resolve()
    elif preset=="danheng":
        atlas=ASSET_DIR / file_name
    else:
        if fmt!="PNG16" or preset not in BUNDLES:
            raise RuntimeError("该体型没有所选格式的内置图集。")
        atlas=ASSET_DIR.parent / "bundles" / BUNDLES[preset]["file"]
    if not atlas.is_file():
        raise RuntimeError("找不到所选 SDF 图集。")
    if external:
        unit = "外部图集原始插值"
    if custom_threshold is not None:
        threshold = custom_threshold
    stamp = atlas.stat()
    asset = f"{atlas}:{stamp.st_size}:{stamp.st_mtime_ns}" if external else (MARKER if preset=="danheng" else f"360sdf_bundled:{preset}:{BUNDLES[preset]['sha256']}")
    for group in bpy.data.node_groups:
        if group.get("sdf_asset_key") == asset and group.get("sdf_uv_name") == uv_name and group.get("sdf_format") == fmt and group.get("sdf_threshold") == threshold:
            textures = [node for node in group.nodes if node.type == "TEX_IMAGE"]
            if len(textures) == 4 and all(node.image is not None and node.image.packed_file for node in textures):
                return group
    if not atlas.is_file() or not LIBRARY.is_file():
        raise RuntimeError("Lad 的图集或节点资产缺失，请重新安装 ZIP。")
    with bpy.data.libraries.load(str(LIBRARY), link=False) as (source, target):
        if GROUP_NAME not in source.node_groups:
            raise RuntimeError("Lad 节点资产版本不匹配。")
        target.node_groups = [GROUP_NAME]
    group = target.node_groups[0]
    if group is None:
        raise RuntimeError("无法载入 Lad SDF 节点。")
    image = None
    created_image = False
    try:
        textures = [node for node in group.nodes if node.type == "TEX_IMAGE"]
        uv_nodes = [node for node in group.nodes if node.type == "UVMAP"]
        if len(textures) != 4 or len(uv_nodes) != 4:
            raise RuntimeError("Lad SDF 节点不是预期的四路采样。")
        image = next((im for im in bpy.data.images if im.get("sdf_asset_key") == asset and im.get("sdf_format") == fmt and im.packed_file), None)
        if image is None:
            image = bpy.data.images.load(str(atlas), check_existing=False)
            created_image = True
            if (not image.size[0] or image.size[0]!=image.size[1] or (not external and image.size[0]!=4096)):
                raise RuntimeError("360SDF 图集必须是可读的正方形图像。")
            image.name = atlas.name if external else f"{BUNDLES[preset]['code']} · 360SDF {fmt}"
            image.colorspace_settings.name = "Non-Color"
            if hasattr(image, "use_half_precision"):
                image.use_half_precision = False
            image.pack()
            image["sdf_asset_key"] = asset
            image["sdf_format"] = fmt
        for node in textures:
            node.image = image
        for node in uv_nodes:
            node.uv_map = uv_name
        group.name = f"360SDF · {atlas.stem} · {fmt}" if external else f"360SDF · {BUNDLES[preset]['code']} · {fmt}"
        group.nodes["SDF 格式阈值"].inputs[1].default_value = threshold
        group.nodes["SDF 格式阈值"].label = f"{fmt} 二分阈值：{threshold:.8g}"
        group["sdf_format"] = fmt
        group["sdf_threshold"] = threshold
        group["sdf_raw_units"] = unit
        group["sdf_asset_key"] = asset
        group["sdf_uv_name"] = uv_name
        group.use_fake_user = True
        return group
    except Exception:
        bpy.data.node_groups.remove(group)
        if created_image and image is not None and not image.users:
            bpy.data.images.remove(image)
        raise
