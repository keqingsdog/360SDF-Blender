"""Bundled geometry/UV-only 360 SDF body-type references."""
from pathlib import Path
from functools import lru_cache
import numpy as np
from . import core

SPECS=(
    ("star","Miss","Miss 体型的模板脸网格与 SDF UV"),
    ("silver","Girl","Girl 体型的模板脸网格与 SDF UV"),
    ("firefly","Maid","Maid 体型的模板脸网格与 SDF UV"),
    ("mika","Boy","Boy 体型的模板脸网格与 SDF UV"),
    ("tribbie","Kid","Kid 体型的模板脸网格与 SDF UV"),
    ("himeko","Lady","Lady 体型的模板脸网格与 SDF UV"),
    ("danheng","Lad","Lad 体型的模板脸网格与 SDF UV"),
    ("face003","Man","Man 体型的模板脸网格与 SDF UV"),
)
NAMES=dict((tag,name) for tag,name,_ in SPECS)
DATA=Path(__file__).parent/"presets"

@lru_cache(maxsize=len(SPECS))
def load(tag):
    if tag not in NAMES:
        raise core.FitError("找不到该体型预设。")
    try:
        with np.load(DATA/(tag+".npz"),allow_pickle=False) as z:
            d={k:z[k] for k in ("vertices","tris","face_indices","face_starts","uv_solve","uv_loops")}
    except (ValueError,OSError,KeyError) as e:
        raise core.FitError(f"预设文件损坏或缺失：{NAMES[tag]}。请重新安装 ZIP。") from e
    if (d["vertices"].ndim!=2 or d["vertices"].shape[1]!=3 or not len(d["vertices"])
            or d["uv_solve"].shape!=(len(d["vertices"]),2)
            or d["uv_loops"].shape!=(len(d["face_indices"]),2)
            or d["face_starts"][0]!=0 or d["face_starts"][-1]!=len(d["face_indices"])):
        raise core.FitError(f"预设数据格式异常：{NAMES[tag]}")
    for a in d.values():a.flags.writeable=False
    return d

def faces(preset):
    d=load(preset); v=d["face_indices"]; k=d["face_starts"]
    return [tuple(v[a:b].tolist()) for a,b in zip(k[:-1],k[1:])]
