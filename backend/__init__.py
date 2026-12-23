"""Bound native CPU pools before NumPy, FAISS or Torch initializes them."""

import os

_threads = os.getenv("XRAG_CPU_THREADS", "2")
if not _threads.isdigit() or not 1 <= int(_threads) <= 32:
    raise ValueError("XRAG_CPU_THREADS must be between 1 and 32")
for _setting in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMBA_NUM_THREADS",
):
    os.environ.setdefault(_setting, _threads)
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
