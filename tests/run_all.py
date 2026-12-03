#!/usr/bin/env python3
"""Run every test module.  Torch-dependent checks skip themselves when torch is
absent, so this is runnable both on the laptop and on the GPU box."""
from __future__ import annotations
import importlib, os, sys, traceback

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

MODULES = ["test_metrics", "test_calibration", "test_data", "test_protocol"]
if os.environ.get("CANVASAD_GPU_TESTS"):
    MODULES.append("test_model")

failed = 0
for name in MODULES:
    mod = importlib.import_module(name)
    print("\n== {} ==".format(name))
    for k in sorted(dir(mod)):
        if not k.startswith("test_"):
            continue
        try:
            getattr(mod, k)()
            print("  ok   {}".format(k))
        except Exception:
            failed += 1
            print("  FAIL {}".format(k))
            traceback.print_exc()
print("\n{} failure(s)".format(failed))
sys.exit(1 if failed else 0)
