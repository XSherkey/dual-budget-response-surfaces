import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "experiments"
V25 = ROOT.parent / "tpds_v25_20261201"
sys.dont_write_bytecode = True
os.environ.setdefault("NUMBA_CACHE_DIR", str(ROOT / ".numba_cache"))
threads = str(len(os.sched_getaffinity(0)))
os.environ.setdefault("NUMBA_NUM_THREADS", threads)
os.environ.setdefault("NUMBA_THREADING_LAYER", "tbb")
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"
PREVIOUS = ROOT.parent / "tpds_final_20261201"
sys.path.insert(0, str(V25))
import numba
import benchmark_tpds as v25
os.environ["NUMBA_NUM_THREADS"] = threads

core, prior, v2 = v25.core, v25.prior, v25.v2



sys.path.append(str(PREVIOUS))
