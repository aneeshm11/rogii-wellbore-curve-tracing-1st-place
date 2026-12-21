"""12-19: build_test.py with alt_var's options ("alt", "sag") active.  build_alt.py '<spec json>' <out dir>   env as build_test.py + ALTDIR, ALT_SKIP"""
import sys, runpy
sys.path.insert(0, "/workspace/scratch/fx"); sys.path.insert(0, "/workspace/scratch/g1"); sys.path.insert(0, "/workspace/rogii/work")
import alt_var
runpy.run_path("/workspace/scratch/g1/build_test.py", run_name="__main__")
