"""ribengine: grows load-bearing ribs inside a finished part without touching its outside."""
import os
# OpenBLAS thrashes on small solves when threaded (measured ~180x slower on a Snapdragon X Elite).
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
