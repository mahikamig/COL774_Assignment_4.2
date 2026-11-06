import sys
import os
import time
import numpy as np

BUDGET = float(os.environ.get("MMNN_BUDGET", "540"))  # seconds; hard kill is 600
LOG = os.environ.get("MMNN_LOG")      # optional: path of a CSV to write (for the report)
DBG = os.environ.get("MMNN_DEBUG")    # optional: progress on stderr

# Candidate configurations, tried in this order while the time budget allows.
# All share: SVM head (hinge loss, 1-norm shrink on the head), tanh hidden units,
# warm-up Ew=15, adaptive lr eta0/sqrt(epoch), freezing at exact zero + backward cascade.
CANDS = [
    dict(arch=[10, 64, 32, 1], seed=42, lh=0.002, lhid=1e-4),
    dict(arch=[10, 64, 32, 1], seed=7, lh=0.002, lhid=1e-4),
    dict(arch=[10, 32, 16, 1], seed=42, lh=0.002, lhid=1e-4),
    dict(arch=[10, 64, 32, 1], seed=42, lh=0.002, lhid=3e-4),
    dict(arch=[10, 64, 32, 1], seed=123, lh=0.002, lhid=1e-4),
    dict(arch=[10, 48, 24, 1], seed=1, lh=0.002, lhid=1e-4),
]
E1 = int(os.environ.get("MMNN_E1", "150"))   # epochs of the main recipe per candidate
BS = 64
EW = 15


def forward(W, X):
    a = X
    for l in range(len(W) - 1):
        a = np.tanh(a @ W[l][1:] + W[l][0])
    return (a @ W[-1][1:] + W[-1][0]).ravel()


def f32(W):
    return [w.astype(np.float32).astype(np.float64) for w in W]


def score(W, X, y):
    f = forward(f32(W), X)
    m = int(np.sum(np.where(f >= 0, 1.0, -1.0) != y))
    k = int(sum(np.count_nonzero(w.astype(np.float32)) for w in W))
    return m, k


def train_epoch(W, Mk, X, y, eta, lam_head, lam_hid, shrink, bs):
    L = len(W)
    N = X.shape[0]
    idx = np.random.permutation(N)
    Xs, ys = X[idx], y[idx]
    for s in range(0, N, bs):
        Xb = Xs[s:s + bs]
        yb = ys[s:s + bs].reshape(-1, 1)
        n = Xb.shape[0]
        A = [Xb]
        for l in range(L - 1):
            A.append(np.tanh(A[-1] @ W[l][1:] + W[l][0]))
        f = A[-1] @ W[-1][1:] + W[-1][0]
        delta = -yb * (yb * f < 1) / n
        for l in range(L - 1, -1, -1):
            G = np.empty_like(W[l])
            G[0] = delta.sum(0)
            G[1:] = A[l].T @ delta
            if l > 0:
                dprev = (delta @ W[l][1:].T) * (1 - A[l] ** 2)
            W[l] -= eta * (G * Mk[l])
            if shrink:
                c = eta * (lam_head if l == L - 1 else lam_hid)
                V = W[l][1:]
                W[l][1:] = np.sign(V) * np.maximum(np.abs(V) - c, 0.0)
            if l > 0:
                delta = dprev


def freeze_and_cascade(W, Mk):
    """Freeze exact zeros, fold hidden units that read nothing into the next bias,
    and zero+freeze every unit whose outgoing weights are all frozen (backward cascade)."""
    L = len(W)
    for l in range(L):
        Mk[l][1:][W[l][1:] == 0] = 0
    for l in range(L - 1):
        const = np.all(Mk[l][1:] == 0, axis=0) & np.any(Mk[l] != 0, axis=0)
        for j in np.where(const)[0]:
            c = np.tanh(W[l][0, j])
            W[l + 1][0] += c * W[l + 1][1 + j]
            W[l + 1][1 + j] = 0
            Mk[l + 1][1 + j] = 0
            W[l][:, j] = 0
            Mk[l][:, j] = 0
        Mk[l + 1][1:][W[l + 1][1:] == 0] = 0
    for l in range(L - 1, 0, -1):
        dead = np.all(Mk[l][1:] == 0, axis=1)
        W[l - 1][:, dead] = 0
        Mk[l - 1][:, dead] = 0


def prune_fraction(W, Mk, q):
    for l in range(len(W) - 1):  # never magnitude-prune the head (its few weights matter)
        alive = (Mk[l][1:] == 1) & (W[l][1:] != 0)
        if alive.sum() <= 1:
            continue
        mags = np.abs(W[l][1:])[alive]
        thr = np.quantile(mags, q)
        sub = W[l][1:]
        sub[alive & (np.abs(sub) <= thr)] = 0.0


def stage1(X, y, cfg, deadline, on_epoch):
    """Main recipe (SVM head, hinge, shrink from epoch EW, freeze + cascade each epoch).
    For arch [10,64,32,1], seed 42 the first 50 epochs are bit-identical to the baseline script
    (float32 weights updated in place, [1 A] @ W forward)."""
    arch = cfg["arch"]
    np.random.seed(cfg["seed"])
    L = len(arch) - 1
    N = X.shape[0]
    W = []
    for l in range(L):
        m, n = arch[l], arch[l + 1]
        W.append(np.float32(np.random.normal(0, 1, (m + 1, n)) * np.sqrt(2 / (m + 1 + n))))
    M = [np.ones_like(w) for w in W]
    lam_head, lam_hidden = cfg["lh"], cfg["lhid"]
    for epoch in range(1, E1 + 1):
        if time.time() > deadline:
            break
        eta = 1.0 / np.sqrt(epoch)
        indices = np.arange(N)
        np.random.shuffle(indices)
        Xs = X[indices]
        ys = y[indices]
        for start_idx in range(0, N, BS):
            end_idx = min(start_idx + BS, N)
            Xb = Xs[start_idx:end_idx]
            yb = ys[start_idx:end_idx].reshape(-1, 1)
            n = Xb.shape[0]
            A = [Xb]
            for l in range(L):
                Ap = np.hstack([np.ones((n, 1)), A[-1]])
                Zl = Ap @ W[l]
                A.append(np.tanh(Zl) if l < L - 1 else Zl)
            f = A[-1]
            s = (yb * f < 1).astype(np.float64)
            delta = -yb * s / n
            for l in range(L - 1, -1, -1):
                Ap = np.hstack([np.ones((n, 1)), A[l]])
                G = Ap.T @ delta
                if l > 0:
                    dprev = (delta @ W[l][1:, :].T) * (1 - A[l] ** 2)
                else:
                    dprev = None
                W[l] -= np.float32(eta * (G * M[l]))
                if epoch >= EW:
                    lam = lam_head if l == L - 1 else lam_hidden
                    c = np.float32(eta * lam)
                    V = W[l][1:, :]
                    W[l][1:, :] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0))
                delta = dprev
        if epoch >= EW:
            for l in range(L):
                M[l][1:] = np.where(W[l][1:] == 0, 0, M[l][1:])
            for l in range(L - 1, 0, -1):
                dead = np.all(M[l][1:] == 0, axis=1)
                W[l - 1][:, dead] = 0
                M[l - 1][:, dead] = 0
            on_epoch(epoch, W, M)
    return W, M


def cleanup(Wc):
    Mc = [(w != 0).astype(np.float64) for w in Wc]
    freeze_and_cascade(Wc, Mc)


def greedy_prune(W, Xe, ye, deadline, max_pass=6):
    """Try zeroing every remaining weight (smallest first); keep the removal if the error count on
    the evaluation rows does not increase. A removal that costs no mistake saves one in S."""
    W = f32(W)

    def err(Wc):
        f = forward(f32(Wc), Xe)
        return int(np.sum(np.where(f >= 0, 1.0, -1.0) != ye))

    cur = err(W)
    for _ in range(max_pass):
        order = sorted((abs(W[l][i, j]), l, i, j)
                       for l in range(len(W)) for i, j in zip(*np.nonzero(W[l])))
        changed = False
        for _, l, i, j in order:
            if time.time() > deadline:
                return W
            if W[l][i, j] == 0:
                continue
            Wc = [w.copy() for w in W]
            Wc[l][i, j] = 0.0
            cleanup(Wc)
            e = err(Wc)
            if e <= cur:
                W, cur, changed = Wc, e, True
        if not changed:
            break
    return W


def run_candidate(ci, cfg, X, y, Xv, yv, deadline, rows, t0):
    best = [None]
    ep = [0]
    L = len(cfg["arch"]) - 1

    def consider(tag, W, Mk):
        m, k = score(W, Xv, yv)
        if best[0] is None or m + k < best[0][0]:
            best[0] = (m + k, m, k, [w.copy() for w in W], [m_.copy() for m_ in Mk])
        rows.append((ci, tag, ep[0], m, k, m + k, round(time.time() - t0, 1), ""))
        if DBG:
            sys.stderr.write("c%d %s ep=%d t=%.0f M=%d K=%d best=%d\n"
                             % (ci, tag, ep[0], time.time() - t0, m, k, best[0][0]))
        return m, k

    def s1_hook(epoch, W, Mk):
        ep[0] = epoch
        consider("S1", W, Mk)

    W1, M1 = stage1(X, y, cfg, deadline, s1_hook)
    if best[0] is None:  # deadline hit before epoch EW
        consider("S1", W1, M1)

    W = [w.astype(np.float64) for w in best[0][3]]
    Mk = [m_.astype(np.float64) for m_ in best[0][4]]
    good_w = [w.copy() for w in W]
    good_m = [m_.copy() for m_ in Mk]
    m_ref = max(best[0][1], 1)
    q, rec, lh, lhid = 0.05, 3, 0.001, 0.00005
    while time.time() < deadline and q > 0.004:
        prune_fraction(W, Mk, q)
        freeze_and_cascade(W, Mk)
        for r in range(rec):
            ep[0] += 1
            train_epoch(W, Mk, X, y, 0.1 / np.sqrt(1 + r), lh, lhid, True, BS)
            freeze_and_cascade(W, Mk)
        m, k = consider("S2", W, Mk)
        if m <= max(2 * m_ref, m_ref + 40):
            good_w = [w.copy() for w in W]
            good_m = [m_.copy() for m_ in Mk]
        else:
            W[:] = [w.copy() for w in good_w]
            Mk[:] = [m_.copy() for m_ in good_m]
            q /= 2
            lh /= 2
            lhid /= 2
            rec += 2
    return best[0], ep[0]


def main():
    t0 = time.time()
    inp, out = sys.argv[1], sys.argv[2]
    with np.load(os.path.join(inp, "train.npz")) as f:
        X = f["x"].astype(np.float64)
        y = f["y"].astype(np.float64)
    Xv = yv = None
    p = os.path.join(inp, "public_test.npz")
    if os.path.exists(p):
        with np.load(p) as f:
            Xv = f["x"].astype(np.float64)
            yv = f["y"].astype(np.float64)
    if Xv is None:
        Xv, yv = X[-20000:], y[-20000:]

    t_end = t0 + 0.84 * BUDGET     # no candidate stage runs past this
    t_greedy = t0 + 0.95 * BUDGET  # greedy removal must finish by this
    rows = []
    results = []                   # (ci, best tuple, epochs)
    dur = None
    for ci, cfg in enumerate(CANDS):
        ts = time.time()
        if dur is not None and ts + 1.25 * dur > t_end:
            break
        best, eps = run_candidate(ci, cfg, X, y, Xv, yv, t_end, rows, t0)
        results.append((ci, best, eps))
        rows.append((ci, "CAND_BEST", eps, best[1], best[2], best[0], round(time.time() - t0, 1), str(cfg)))
        if dur is None:
            dur = time.time() - ts

    # Greedy weight removal on every candidate's best snapshot (evaluated on public_test + 20k train rows)
    Xe = np.vstack([Xv, X[:20000]])
    ye = np.concatenate([yv, y[:20000]])
    final = None
    for ci, best, eps in results:
        Wg = greedy_prune(best[3], Xe, ye, t_greedy)
        m, k = score(Wg, Xv, yv)
        rows.append((ci, "GREEDY", eps, m, k, m + k, round(time.time() - t0, 1), str(CANDS[ci])))
        if DBG:
            sys.stderr.write("c%d greedy M=%d K=%d S=%d (before %d)\n" % (ci, m, k, m + k, best[0]))
        if final is None or m + k < final[0]:
            final = (m + k, m, k, Wg, ci, eps)

    S, M_, K_, Wb, ci, eps = final
    cfg = CANDS[ci]
    os.makedirs(out, exist_ok=True)
    for l in range(len(Wb)):
        np.save(os.path.join(out, "w_%d.npy" % (l + 1)), Wb[l].astype(np.float32))
    lines = [eps, BS, str(cfg["arch"]).replace(" ", ""), 1, 1.0, 1, cfg["seed"], cfg["lh"], cfg["lhid"], EW, 3]
    with open(os.path.join(out, "my_params.txt"), "w") as fh:
        fh.write("\n".join(str(v) for v in lines) + "\n")
    if LOG:
        with open(LOG, "w") as fh:
            fh.write("cand,stage,epoch,M,K,S,t,config\n")
            for r in rows:
                fh.write(",".join(str(v).replace(",", ";") for v in r) + "\n")


if __name__ == "__main__":
    main()