"""python scripts/run_stage.py <main|alpha|scale|robust|privacy|datasets|merge>"""
import os, sys, time
os.environ["OMP_NUM_THREADS"] = "1"; os.environ["FEDSYNAI_THREADS"] = "1"
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import torch; torch.set_num_threads(1)
from fedsynai import suite
st = sys.argv[1]; t = time.time()
fn = {"main": suite.stage_main, "alpha": suite.stage_alpha, "scale": suite.stage_scale, "robust": suite.stage_robust,
      "privacy": suite.stage_privacy, "datasets": suite.stage_datasets, "merge": suite.merge_results}[st]
fn()
print(f"stage {st} finished in {time.time()-t:.0f}s")
