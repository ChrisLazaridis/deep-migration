from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys


def test_serving_imports_do_not_load_generation_dependencies():
    code_root = Path(__file__).resolve().parents[1]
    script = r'''
import builtins
import sys

real_import = builtins.__import__
blocked = {"wbdata", "requests", "geopy", "openpyxl", "xlrd"}

def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name.split(".", 1)[0] in blocked:
        raise ModuleNotFoundError(f"blocked generation-only dependency: {name}")
    return real_import(name, globals, locals, fromlist, level)

builtins.__import__ = guarded_import
from Gravity.get import get_conflict_data, get_dyadic_resistance, get_gravity_data, get_node_culture
from Gravity import get_conflict_data as package_conflict

assert get_conflict_data is package_conflict
assert "Gravity.downloader" not in sys.modules
assert "wbdata" not in sys.modules
'''
    env = os.environ.copy()
    env["PYTHONPATH"] = str(code_root)
    completed = subprocess.run(
        [sys.executable, "-c", script],
        cwd=code_root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
