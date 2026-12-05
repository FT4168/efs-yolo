"""
把 EFS 自定义模块注册进 ultralytics 的 parse_model 白名单。
只需在每个新环境里跑一次：python patch_ultralytics.py
"""
import pathlib, re, sys
import ultralytics

p = pathlib.Path(ultralytics.__file__).parent / "nn" / "tasks.py"
src = p.read_text(encoding="utf-8")

if "GSConv," in src and "VoVGSCSP," in src:
    print("已经打过补丁，跳过")
    sys.exit(0)

old = "    base_modules = frozenset(\n        {\n            Classify,\n            Conv,"
new = "    base_modules = frozenset(\n        {\n            Classify,\n            GSConv,\n            VoVGSCSP,\n            Conv,"
if old not in src:
    print("!! base_modules 结构已变，需要手动处理", file=sys.stderr)
    sys.exit(1)
p.write_text(src.replace(old, new, 1), encoding="utf-8")
print(f"已补丁 {p}")
