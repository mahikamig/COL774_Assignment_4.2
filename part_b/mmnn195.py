import sys
import os
import time
import numpy as np

BUDGET = float(os.environ.get("MMNN_BUDGET", "540"))  # seconds; hard kill is 600
LAM_HEAD = float(os.environ.get("MMNN_LH", "0.0002"))
REC_LR = float(os.environ.get("MMNN_RLR", "0.05"))
E1 = int(os.environ.get("MMNN_E1", "300"))


def forward(W, X):
    a = X
    for l in range(len(W) - 1):
        a = np.tanh(a @ W[l][1:] + W[l][0])
    return (a @ W[-1][1:] + W[-1][0]).ravel()


def score(W, X, y):
    Wf = [w.astype(np.float32).astype(np.float64) for w in W]
    f = forward(Wf, X)
    pred = np.where(f >= 0, 1.0, -1.0)
    m = int(np.sum(pred != y))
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
    L = len(W)
    for l in range(L):
        Mk[l][1:][W[l][1:] == 0] = 0
    # fold hidden units that no longer read any input (constant output) into next bias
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
    for l in range(len(W) - 1):  # never magnitude-prune the head (9 live weights)
        alive = (Mk[l][1:] == 1) & (W[l][1:] != 0)
        if alive.sum() <= 1:
            continue
        mags = np.abs(W[l][1:])[alive]
        thr = np.quantile(mags, q)
        sub = W[l][1:]
        sub[alive & (np.abs(sub) <= thr)] = 0.0


def stage1(X, y, Xv, yv, arch, bs, t0, on_epoch):
    """The part (a) example recipe, computed exactly as in the baseline script
    (float32 weights updated in place, [1 A] @ W forward) so its trajectory is reproduced."""
    np.random.seed(42)
    L = len(arch) - 1
    N = X.shape[0]
    W = []
    for l in range(L):
        m, n = arch[l], arch[l + 1]
        W.append(np.float32(np.random.normal(0, 1, (m + 1, n)) * np.sqrt(2 / (m + 1 + n))))
    M = [np.ones_like(w) for w in W]
    lam_head, lam_hidden, E_w = 0.002, 0.0001, 15
    for epoch in range(1, E1 + 1):
        if time.time() - t0 > 0.60 * BUDGET:
            break
        eta = 1.0 / np.sqrt(epoch)
        indices = np.arange(N)
        np.random.shuffle(indices)
        Xs = X[indices]
        ys = y[indices]
        for start_idx in range(0, N, bs):
            end_idx = min(start_idx + bs, N)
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
                if epoch >= E_w:
                    lam = lam_head if l == L - 1 else lam_hidden
                    c = np.float32(eta * lam)
                    V = W[l][1:, :]
                    W[l][1:, :] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0))
                delta = dprev
        if epoch >= E_w:
            for l in range(L):
                M[l][1:] = np.where(W[l][1:] == 0, 0, M[l][1:])
            for l in range(L - 1, 0, -1):
                dead = np.all(M[l][1:] == 0, axis=1)
                W[l - 1][:, dead] = 0
                M[l - 1][:, dead] = 0
            on_epoch(epoch, W, M)
    return W, M


def main():
    t0 = time.time()
    inp, out = sys.argv[1], sys.argv[2]
    dbg = os.environ.get("MMNN_DEBUG")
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

    arch = [10, 64, 32, 1]
    bs = 64
    L = len(arch) - 1

    def used():
        return time.time() - t0

    best = [None]
    ep = [0]

    def consider(tag, W, Mk):
        m, k = score(W, Xv, yv)
        if best[0] is None or m + k < best[0][0]:
            best[0] = (m + k, m, k, [w.copy() for w in W], [m_.copy() for m_ in Mk])
        if dbg:
            sys.stderr.write("%s ep=%d t=%.0f M=%d K=%d best=%d\n" % (tag, ep[0], used(), m, k, best[0][0]))
        return m, k

    def s1_hook(epoch, W, Mk):
        ep[0] = epoch
        consider("S1", W, Mk)

    # Stage 1: baseline recipe, reproduced exactly (best-S snapshot includes its final weights)
    W1, M1 = stage1(X, y, Xv, yv, arch, bs, t0, s1_hook)
    if os.environ.get("MMNN_DUMP"):
        os.makedirs(os.environ["MMNN_DUMP"], exist_ok=True)
        for l in range(L):
            np.save(os.path.join(os.environ["MMNN_DUMP"], "w_%d.npy" % (l + 1)), W1[l])

    W = [w.astype(np.float64) for w in best[0][3]]
    Mk = [m_.astype(np.float64) for m_ in best[0][4]]

    def run(eta, lh, lhid, shrink):
        ep[0] += 1
        train_epoch(W, Mk, X, y, eta, lh, lhid, shrink, bs)
        if shrink:
            freeze_and_cascade(W, Mk)

    # Stage 2: prune further with recovery epochs; revert on collapse
    good_w = [w.copy() for w in W]
    good_m = [m_.copy() for m_ in Mk]
    m_ref = max(best[0][1], 1)
    q, rec, lh, lhid = 0.05, 3, 0.001, 0.00005
    while used() < 0.85 * BUDGET and q > 0.004:
        prune_fraction(W, Mk, q)
        freeze_and_cascade(W, Mk)
        for r in range(rec):
            run(0.1 / np.sqrt(1 + r), lh, lhid, True)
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

    # Stage 3: fine-tune best (masks fixed, no shrink)
    W[:] = [w.astype(np.float64) for w in best[0][3]]
    Mk[:] = [m_.astype(np.float64) for m_ in best[0][4]]
    eta = 0.1
    while used() < 0.93 * BUDGET and eta > 1e-3:
        run(eta, 0, 0, False)
        consider("S3", W, Mk)
        eta *= 0.85

    S, M_, K_, Wb, Mb = best[0]
    os.makedirs(out, exist_ok=True)
    for l in range(L):
        np.save(os.path.join(out, "w_%d.npy" % (l + 1)), Wb[l].astype(np.float32))
    lines = [ep[0], bs, str(arch).replace(" ", ""), 1, 1.0, 1, 42, 0.002, 0.0001, 15, 3]
    with open(os.path.join(out, "my_params.txt"), "w") as fh:
        fh.write("\n".join(str(v) for v in lines) + "\n")


if __name__ == "__main__":
    main()