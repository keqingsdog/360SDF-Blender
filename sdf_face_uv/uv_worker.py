"""Blender background CLI entry point for a private mesh snapshot."""
from pathlib import Path
import sys
import traceback

root=Path(sys.argv[sys.argv.index("--")+1])
sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
from sdf_face_uv import register
from sdf_face_uv import uv_job
try:
    register()
    uv_job.worker(root)
except Exception as e:
    uv_job.write_json(root/"error.json",str(e))
    traceback.print_exc()
    raise
