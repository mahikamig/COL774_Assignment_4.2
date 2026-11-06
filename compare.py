import os, sys
import numpy as np

cfg, out = sys.argv[1], sys.argv[2]
ref = os.path.join("checker_weights", cfg)
L = len(os.listdir(os.path.join(ref, "final")))
ok = True

for i in range(1, L + 1):
    a = np.load(os.path.join(ref, "final", f"ac_w_{i}.npy"))
    b = np.load(os.path.join(out, f"w_{i}.npy"))
    same = a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b)
    ok = ok and same
    print(f"w_{i}: match={same} shape={b.shape} type={b.dtype} nonzero={np.count_nonzero(b)} (ref {np.count_nonzero(a)})")

with open(os.path.join(ref, "trace.txt")) as f:
    t_ref = f.read().split()
with open(os.path.join(out, "trace.txt")) as f:
    t_out = f.read().split()
ok = ok and t_ref == t_out
print("trace match:", t_ref == t_out)
print(cfg, "PASS" if ok else "FAIL")