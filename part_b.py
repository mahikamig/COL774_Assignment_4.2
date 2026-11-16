##starting from neural_a.py

import sys
import os
import time
import numpy as np

# clock starts when the program starts
START_TIME = time.time()
# stop everything after about 8 minutes (limit is 10)
TIME_BUDGET = 540.0
# dont start a new try if less than this is left
MIN_RUN_TIME = 40.0
# hidden test set size, used to scale the error count
N_TEST = 20000
# held out train rows used for choosing the best model
SELECTION_TRAIN_ROWS = 40000
# part of train rows used for training, rest is held out
TRAIN_FRACTION = 0.80

# all my settings, same names as param.txt plus a few extra
PARAMS = {
    "batch":         64,
    "arch":          [10, 12, 12, 12, 1],
    "archs":         [[10, 12, 12, 12, 1], [10, 16, 16, 16, 1], [10, 14, 14, 10, 1], [10, 14, 12, 8, 1]],
    "lr_type":       1,
    "lr":            1.0,
    "act":           1,
    "seed":          12345,
    "lam_head":      1e-3,
    "lam_hidden":    1e-4,
    "E_w":           14,
    "P":             15,
    "momentum":      0.0,
    "E_w_max":       40,
    "warm_err":      0.0,
    "abort_err":     0.01,
    "sparse_epochs": 36,
    "tau":           1e-3,
    "ft_lr":         0.3,
    "ft_batch":      64,
    "ft_rows":       60000,
    "final_ft_rows": 200000,
    "chunk":         16,
    "prune_trials":  30,
    "prune_time":    60.0,
}


def load_data(input_path):
    # load train data and also public test (used as validation)
    with np.load(os.path.join(input_path, "train.npz")) as f:
        X = f["x"].astype(np.float64)
        y = f["y"].astype(np.float64)
    X_test = y_test = None
    test_path = os.path.join(input_path, "public_test.npz")
    if os.path.exists(test_path):
        with np.load(test_path) as f:
            X_test = f["x"].astype(np.float64)
            y_test = f["y"].astype(np.float64)
    return X, y, X_test, y_test


def save_weights(weights, output_path):
    os.makedirs(output_path, exist_ok=True)
    for l, W in enumerate(weights, start=1):
        np.save(os.path.join(output_path, f"w_{l}.npy"), W)


def write_params(result, p, output_path):
    # 11 lines in the same order as param.txt
    lines = [
        str(result["epochs_done"]),
        str(p["batch"]),
        "[" + ",".join(str(a) for a in p["arch"]) + "]",
        str(p["lr_type"]),
        repr(float(p["lr"])),
        str(p["act"]),
        str(result["seed"]),
        repr(float(p["lam_head"])),
        repr(float(p["lam_hidden"])),
        str(result["E_w_used"]),
        str(p["P"]),
    ]
    with open(os.path.join(output_path, "my_params.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


def tanh(z):
    return np.tanh(z)


def tanh_derivative(a):
    return 1 - a**2


# to make (m+1) columns
def add_bias_column(A):
    new_A = np.ones((A.shape[0], A.shape[1] + 1), dtype=np.float64)
    new_A[:, 1:] = A
    return new_A


def initialize_weights(arch, seed):
    np.random.seed(seed)
    weights = []
    for l in range(1, len(arch)):
        m = arch[l-1]
        n = arch[l]
        W = np.float32(np.random.normal(0, 1, (m + 1, n)) * np.sqrt(2 / (m + 1 + n)))
        weights.append(W)
    return weights


def initialize_masks(weights):
    return [np.ones_like(W) for W in weights]


def initialize_velocities(weights):
    # momentum memory, starts at zero
    return [np.zeros(W.shape, dtype=np.float64) for W in weights]


def reshape_labels(y):
    return y.reshape(-1, 1)


def build_selection_set(X, Y, seed):
    # 80% of train rows to train, the rest held out to pick the best model
    order = np.random.default_rng(seed).permutation(X.shape[0])
    n_fit = int(TRAIN_FRACTION * X.shape[0])
    fit, held = order[:n_fit], order[n_fit:][:SELECTION_TRAIN_ROWS]
    return X[fit], Y[fit], X[held], Y[held]


def forward_pass(X, weights):
    # we would need X, z and activations of each layer
    # we will store As and Zs in lists
    As = [X]
    Zs = []
    for i in range(len(weights)):
        W = weights[i]
        Z = add_bias_column(As[-1]) @ W
        if i == len(weights) - 1:
            A=Z
        else:
            A = tanh(Z)
        As.append(A)
        Zs.append(Z)
    return As, Zs


def count_misclassified(X, Y, weights):
    # predict +1 if f >= 0 else -1 and count mistakes
    As, Zs = forward_pass(X, weights)
    predictions = np.where(As[-1] >= 0, 1.0, -1.0)
    return int(np.sum(predictions != Y))


def count_nonzero_weights(weights):
    # K = all non zero entries, biases included
    return int(sum(np.count_nonzero(W) for W in weights))


def estimate_score(X_sel, Y_sel, weights):
    # guess of S = M + K, mistakes scaled to a 20000 row test set
    m_est = N_TEST * count_misclassified(X_sel, Y_sel, weights) / X_sel.shape[0]
    k = count_nonzero_weights(weights)
    return m_est + k, m_est, k


def copy_weights(weights):
    # save a copy so later training doesnt change it
    return [W.copy() for W in weights]


def hinge_output_error(f, Y):
    ##formula given in notes
    n= Y.shape[0]
    s= (Y*f < 1).astype(np.float64)
    return -Y*s/n


def compute_gradients(weights, A_augs, Zs, As, Y):
    # now backward pass
    delta_L = hinge_output_error(As[-1], Y)
    # now we will calculate the gradients for each layer
    # loop from L-1 to 0
    grads = [None] * len(weights)
    for l in range(len(weights) - 1, -1, -1):
        dl_dwl = A_augs[l].T @ delta_L
        grads[l] = dl_dwl
        # now we would need previous delta
        if l > 0:
            prev_delta = (delta_L @ weights[l][1:].T) * tanh_derivative(As[l])
            # now we need to set delta_L to prev_delta for next iteration
            delta_L = prev_delta
    return grads


def learning_rate_for_epoch(lr0, lr_type, epoch):
    if lr_type == 0:
        return lr0
    elif lr_type == 1:
        return lr0 / np.sqrt(epoch)


def update_weights(weights, grads, M, velocities, eta, lam_scale, p):
    L= len(weights)
    mu = p["momentum"]
    for l in range(L):
        # momentum step, frozen weights get no gradient
        velocities[l] *= mu
        velocities[l] += grads[l] * M[l]
        weights[l] -= eta * velocities[l]
        ##shrinkage has to take place here
        if lam_scale > 0:
            if l==L-1:
                lam = p["lam_head"]
            else:
                lam= p["lam_hidden"]
            c= np.float32(eta / (1 - mu) * lam * lam_scale)
            V= weights[l][1:]
            weights[l][1:]= np.sign(V)* np.maximum(np.abs(V)- c, np.float32(0))
        # frozen weights stay exactly zero
        weights[l] *= M[l]


def freeze_and_cascade(weights, M, tau):
    ##freeze non bias weights simply
    ##some outgoing unit's weights becomes zero
    L= len(weights)
    for l in range(L):
        W_without_bias= weights[l][1:]
        # very small weights are made exactly zero
        W_without_bias[np.abs(W_without_bias) < tau]= 0
        M_without_bias= M[l][1:]
        M_without_bias[W_without_bias==0]=0
    for l in range(L-1, 0, -1):
        M_outwards= M[l][1:]
        dead= np.all(M_outwards==0, axis=1)
        weights[l-1][:, dead]= 0
        M[l-1][:, dead]= 0
    # unit with no inputs left just gives a constant
    # so add that constant to the next layer bias and remove the unit
    for l in range(L-1):
        M_inwards= M[l][1:]
        constant= np.all(M_inwards==0, axis=0) & np.any(M[l+1][1:]!=0, axis=1)
        for j in np.where(constant)[0]:
            weights[l+1][0] += np.tanh(weights[l][0, j]) * weights[l+1][1+j]
            M[l+1][0][weights[l+1][0] != 0] = 1
            weights[l+1][1+j] = 0
            M[l+1][1+j] = 0
            weights[l][0, j] = 0
            M[l][0, j] = 0


def one_epoch(weights, M, X, Y, lr, batch, lam_scale, p):
    # one pass over the rows in random order
    velocities = initialize_velocities(weights)
    perm = np.random.permutation(X.shape[0])
    for t in range(0, len(perm), batch):
        idx = perm[t:t + batch]
        # forward pass
        As, Zs = forward_pass(X[idx], weights)
        # backward pass
        grads = compute_gradients(weights, [add_bias_column(a) for a in As], Zs, As, Y[idx])
        # update weights
        update_weights(weights, grads, M, velocities, lr, lam_scale, p)


def train_one_run(X, Y, X_sel, Y_sel, p, seed, deadline):
    # now need to train the loop
    weights = initialize_weights(p["arch"], seed)
    np.random.seed(seed)
    M = initialize_masks(weights)
    e = 0
    # warm up: train without shrink till no mistakes on held out rows
    while True:
        e += 1
        lr = learning_rate_for_epoch(p["lr"], p["lr_type"], e)
        one_epoch(weights, M, X, Y, lr, p["batch"], 0.0, p)
        err = count_misclassified(X_sel, Y_sel, weights) / X_sel.shape[0]
        if e >= p["E_w"] and err <= p["warm_err"]:
            break
        # stuck with too many mistakes, give up this try
        if e >= p["E_w_max"]:
            if err > p["abort_err"]:
                return {"aborted": True}
            break
        if time.time() > deadline:
            return {"aborted": True}
    E_w_used = e + 1
    # shrink: L1 for a fixed number of epochs, keep the epoch with lowest S
    score, m_est, k = estimate_score(X_sel, Y_sel, weights)
    best = {"weights": copy_weights(weights), "M": [m.copy() for m in M], "S": score}
    for _ in range(p["sparse_epochs"]):
        e += 1
        lr = learning_rate_for_epoch(p["lr"], p["lr_type"], e)
        one_epoch(weights, M, X, Y, lr, p["batch"], 1.0, p)
        freeze_and_cascade(weights, M, p["tau"])
        score, m_est, k = estimate_score(X_sel, Y_sel, weights)
        if score < best["S"]:
            best = {"weights": copy_weights(weights), "M": [m.copy() for m in M], "S": score}
        if time.time() > deadline:
            break
    # cut what is not needed, checking the score after every cut
    prune_deadline = min(deadline, time.time() + p["prune_time"])
    weights, M, score = greedy_prune_weights(best["weights"], best["M"], X, Y, X_sel, Y_sel, p, prune_deadline)
    return {"weights": weights, "M": M, "S": score, "seed": seed, "arch": p["arch"],
            "epochs_done": e, "E_w_used": E_w_used, "aborted": False}


def fine_tune_weights(weights, M, X, Y, p, rows):
    # train only the non zero weights a bit more on some random rows, no shrink
    idx = np.random.choice(X.shape[0], min(rows, X.shape[0]), replace=False)
    one_epoch(weights, M, X[idx], Y[idx], p["ft_lr"], p["ft_batch"], 0.0, p)
    return weights


def try_cut(weights, M, score, cut, X, Y, X_sel, Y_sel, p):
    # make the cut on a copy, fine tune, keep it only if S goes down
    new_weights = copy_weights(weights)
    new_M = [m.copy() for m in M]
    cut(new_weights, new_M)
    freeze_and_cascade(new_weights, new_M, p["tau"])
    fine_tune_weights(new_weights, new_M, X, Y, p, p["ft_rows"])
    new_score = estimate_score(X_sel, Y_sel, new_weights)[0]
    if new_score < score:
        return new_weights, new_M, new_score, True
    return weights, M, score, False


def greedy_prune_weights(weights, M, X, Y, X_sel, Y_sel, p, deadline):
    score = estimate_score(X_sel, Y_sel, weights)[0]
    L = len(weights)
    # first try removing whole hidden units, weakest ones first
    for l in range(L - 1):
        alive = np.where(np.any(M[l + 1][1:] != 0, axis=1))[0]
        order = alive[np.argsort(np.abs(weights[l + 1][1:][alive]).sum(axis=1))]
        for j in order:
            if time.time() > deadline:
                return weights, M, score
            def cut(W, Mc, l=l, j=j):
                W[l][:, j] = 0
                Mc[l][:, j] = 0
                W[l + 1][1 + j] = 0
                Mc[l + 1][1 + j] = 0
            weights, M, score, _ = try_cut(weights, M, score, cut, X, Y, X_sel, Y_sel, p)
    # then chunks of the smallest weights, chunk is halved when a cut makes S worse
    chunk = p["chunk"]
    fails = 0
    skip = set()
    while time.time() < deadline:
        candidates = []
        for l in range(L):
            for a, b in zip(*np.nonzero(M[l])):
                if (l, a, b) not in skip:
                    candidates.append((abs(float(weights[l][a, b])), l, a, b))
        if not candidates:
            break
        candidates.sort()
        group = candidates[:chunk]
        def cut(W, Mc, group=group):
            for _, l, a, b in group:
                W[l][a, b] = 0
                Mc[l][a, b] = 0
        weights, M, score, kept = try_cut(weights, M, score, cut, X, Y, X_sel, Y_sel, p)
        if kept:
            fails = 0
        elif chunk > 1:
            chunk //= 2
        else:
            # this single weight is needed, skip it from now on
            skip.add(group[0][1:])
            fails += 1
            if fails >= p["prune_trials"]:
                break
    return weights, M, score


def polish_weights(result, X, Y, X_sel, Y_sel, p):
    # one last fine tune on all train rows, keep it only if S does not get worse
    weights = copy_weights(result["weights"])
    M = [m.copy() for m in result["M"]]
    fine_tune_weights(weights, M, X, Y, p, p["final_ft_rows"])
    if estimate_score(X_sel, Y_sel, weights)[0] <= result["S"]:
        result["weights"] = weights
    return result


def train(X, y, X_test, y_test, p, output_path):
    # train the networks in turn with new seeds till time runs out, keep the best one
    # public test is not used, the held out train rows pick the model
    Y = reshape_labels(y)
    X_fit, Y_fit, X_sel, Y_sel = build_selection_set(X, Y, p["seed"])
    budget_end = START_TIME + TIME_BUDGET
    best = None
    run = 0
    # keep going a little longer only if every try so far got stuck
    while time.time() < budget_end - MIN_RUN_TIME or (best is None and time.time() < budget_end + 30):
        p_run = dict(p, arch=p["archs"][run % len(p["archs"])])
        seed = p["seed"] + 1000 * run
        result = train_one_run(X_fit, Y_fit, X_sel, Y_sel, p_run, seed, budget_end - 20)
        run += 1
        if result["aborted"]:
            continue
        # new best: save files right away so nothing is lost if killed
        if best is None or result["S"] < best["S"]:
            best = result
            best["p"] = p_run
            save_weights(best["weights"], output_path)
            write_params(best, p_run, output_path)
    best = polish_weights(best, X, Y, X_sel, Y_sel, best["p"])
    write_params(best, best["p"], output_path)
    return best["weights"]


def main():
    if len(sys.argv) != 3:
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]

    p = PARAMS
    X, y, X_test, y_test = load_data(input_path)

    os.makedirs(output_path, exist_ok=True)
    weights = train(X, y, X_test, y_test, p, output_path)

    save_weights(weights, output_path)


if __name__ == "__main__":
    main()