##starting from neural_a.py

import sys
import os
import time
import numpy as np

# clock starts when the program starts
START_TIME = time.time()
# stop everything after 9 minutes (limit is 10)
TIME_BUDGET = 540.0
# dont start a new try if less than this is left
MIN_RUN_TIME = 60.0
# hidden test set size, used to scale the error count
N_TEST = 20000
# extra train rows used for choosing the best model
SELECTION_TRAIN_ROWS = 40000

# all my settings, same names as param.txt plus a few extra
PARAMS = {
    "epochs":        150,
    "batch":         128,
    "arch":          [10, 16, 8, 6, 1],
    "lr_type":       1,
    "lr":            0.1,
    "act":           1,
    "seed":          12345,
    "lam_head":      1e-3,
    "lam_hidden":    1e-3,
    "E_w":           15,
    "P":             15,
    "momentum":      0.9,
    "E_w_max":       45,
    "warm_err":      0.005,
    "warm_patience": 6,
    "abort_err":     0.015,
    "abort_after":   30,
    "ramp":          10,
    "tau":           1e-3,
    "max_time":      160.0,
    "ft_epochs":     2,
    "ft_lr":         0.02,
    "prune_rounds":  3,
    "prune_tol":     0.6,
    "sv_dup":        30,
    "sv_from":       20,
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


def build_selection_set(X, Y, X_test, Y_test, seed):
    # public test + some random train rows, used to pick the best model
    np.random.seed(seed)
    idx = np.random.choice(X.shape[0], size=min(SELECTION_TRAIN_ROWS, X.shape[0]), replace=False)
    if X_test is None:
        return X[idx], Y[idx]
    return np.vstack([X_test, X[idx]]), np.vstack([Y_test, Y[idx]])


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


def add_support_vector_copies(X, Y, weights, perm, copies):
    # points with y f < 1 get extra copies so rare wrong cells pull harder
    As, Zs = forward_pass(X, weights)
    sv = np.where((Y * As[-1] < 1).ravel())[0]
    if len(sv) == 0:
        return perm
    idx = np.concatenate([perm] + [sv] * copies)
    return idx[np.random.permutation(len(idx))]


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


def train_one_run(X, Y, X_sel, Y_sel, p, seed, deadline, allow_abort):
    # now need to train the loop
    weights = initialize_weights(p["arch"], seed)
    M = initialize_masks(weights)
    velocities = initialize_velocities(weights)
    N = X.shape[0]
    epochs = p["epochs"]
    batch = p["batch"]
    start = None
    best = None
    since = 0
    warm_best = np.inf
    warm_since = 0
    aborted = False
    epochs_done = 0

    for e in range(1, epochs + 1):
        # stop if this try is out of time
        if time.time() > deadline:
            break
        # get learning rate, constant within an epoch
        lr = learning_rate_for_epoch(p["lr"], p["lr_type"], e)
        # shrink only after warm up, slowly increase it over ramp epochs
        constrained = start is not None and e >= start
        lam_scale = 0.0
        if constrained:
            lam_scale = min(1.0, (e - start + 1) / p["ramp"])
        # shuffle rows every epoch
        perm = np.random.permutation(N)
        if p["sv_dup"] > 0 and e > p["sv_from"]:
            perm = add_support_vector_copies(X, Y, weights, perm, p["sv_dup"])
        # now we will do batch training
        for t in range(0, len(perm), batch):
            idx = perm[t:t + batch]
            curr_X = X[idx]
            # forward pass
            As, Zs = forward_pass(curr_X, weights)
            # backward pass
            grads = compute_gradients(weights, [add_bias_column(a) for a in As], Zs, As, Y[idx])
            # update weights
            update_weights(weights, grads, M, velocities, lr, lam_scale, p)
            if (t // batch) % 256 == 255 and time.time() > deadline:
                break
        epochs_done = e
        # end of epoch
        if constrained:
            freeze_and_cascade(weights, M, p["tau"])
            for l in range(len(velocities)):
                velocities[l] *= M[l]

        score, m_est, k = estimate_score(X_sel, Y_sel, weights)
        # warm up: decide when to start shrinking, or give up if stuck
        if start is None:
            err = m_est / N_TEST
            if m_est < 0.97 * warm_best:
                warm_best, warm_since = m_est, 0
            else:
                warm_since += 1
            plateau = warm_since >= p["warm_patience"]
            # learned well enough, start shrinking next epoch
            if e >= p["E_w"] and (err <= p["warm_err"] or (plateau and err <= p["abort_err"])):
                start = e + 1
            # stuck with too many mistakes, give up this try
            elif allow_abort and e >= p["abort_after"] and plateau and err > p["abort_err"]:
                aborted = True
                break
            elif e >= p["E_w_max"]:
                start = e + 1
        # after warm up: keep the epoch with lowest S, stop if no gain for P epochs
        elif constrained:
            if best is None or score < best["S"]:
                best = {"weights": copy_weights(weights), "S": score, "M_est": m_est, "K": k}
                since = 0
            else:
                since += 1
                if since >= p["P"]:
                    break

    if best is None:
        score, m_est, k = estimate_score(X_sel, Y_sel, weights)
        best = {"weights": copy_weights(weights), "S": score, "M_est": m_est, "K": k}
    best["seed"] = seed
    best["epochs_done"] = epochs_done
    best["aborted"] = aborted
    best["E_w_used"] = start if start is not None else epochs_done + 1
    return best


def fine_tune_weights(weights, X, Y, p, epochs, lr, deadline):
    # train only the non zero weights a bit more, no shrink
    M = [(W != 0).astype(np.float32) for W in weights]
    velocities = initialize_velocities(weights)
    N = X.shape[0]
    batch = p["batch"]
    for e in range(epochs):
        if time.time() > deadline:
            break
        perm = np.random.permutation(N)
        if p["sv_dup"] > 0:
            perm = add_support_vector_copies(X, Y, weights, perm, p["sv_dup"])
        for t in range(0, len(perm), batch):
            idx = perm[t:t + batch]
            As, Zs = forward_pass(X[idx], weights)
            grads = compute_gradients(weights, [add_bias_column(a) for a in As], Zs, As, Y[idx])
            update_weights(weights, grads, M, velocities, lr, 0.0, p)
            if (t // batch) % 256 == 255 and time.time() > deadline:
                break
    return weights


def greedy_prune_weights(weights, X_sel, Y_sel, tol, deadline):
    # try removing things, keep the removal if it adds less mistakes than weights it saves
    L = len(weights)
    base_errors = count_misclassified(X_sel, Y_sel, weights)
    scale = N_TEST / X_sel.shape[0]

    # first try removing whole hidden units
    for l in range(L - 1):
        for j in range(weights[l].shape[1]):
            if time.time() > deadline:
                return weights
            k = np.count_nonzero(weights[l][:, j]) + np.count_nonzero(weights[l + 1][1 + j])
            if k == 0:
                continue
            column = weights[l][:, j].copy()
            row = weights[l + 1][1 + j].copy()
            weights[l][:, j] = 0
            weights[l + 1][1 + j] = 0
            errors = count_misclassified(X_sel, Y_sel, weights)
            if (errors - base_errors) * scale < tol * k:
                base_errors = errors
            else:
                weights[l][:, j] = column
                weights[l + 1][1 + j] = row

    # then try single weights, smallest first
    candidates = []
    for l in range(L):
        rows, cols = np.nonzero(weights[l])
        for a, b in zip(rows, cols):
            candidates.append((abs(weights[l][a, b]), l, a, b))
    candidates.sort()
    for i, (_, l, a, b) in enumerate(candidates):
        if i % 16 == 0 and time.time() > deadline:
            break
        value = weights[l][a, b]
        if value == 0:
            continue
        weights[l][a, b] = 0
        errors = count_misclassified(X_sel, Y_sel, weights)
        if (errors - base_errors) * scale < tol:
            base_errors = errors
        else:
            weights[l][a, b] = value

    # clean up dead units
    M = [(W != 0).astype(np.float32) for W in weights]
    freeze_and_cascade(weights, M, 0.0)
    return weights


def polish_weights(result, X, Y, X_sel, Y_sel, p, deadline):
    # few rounds of fine tune + prune, keep whatever gives lowest S
    np.random.seed(result["seed"] + 7)
    weights = copy_weights(result["weights"])
    best = dict(result)
    for r in range(p["prune_rounds"]):
        if time.time() > deadline:
            break
        weights = fine_tune_weights(weights, X, Y, p, p["ft_epochs"], p["ft_lr"], deadline)
        score, m_est, k = estimate_score(X_sel, Y_sel, weights)
        if score < best["S"]:
            best.update(weights=copy_weights(weights), S=score, M_est=m_est, K=k)
        weights = greedy_prune_weights(weights, X_sel, Y_sel, p["prune_tol"], deadline)
        score, m_est, k = estimate_score(X_sel, Y_sel, weights)
        if score < best["S"]:
            best.update(weights=copy_weights(weights), S=score, M_est=m_est, K=k)
        else:
            weights = copy_weights(best["weights"])
    # one last small fine tune
    if time.time() < deadline:
        weights = fine_tune_weights(copy_weights(best["weights"]), X, Y, p, 1, p["ft_lr"] * 0.5, deadline)
        score, m_est, k = estimate_score(X_sel, Y_sel, weights)
        if score < best["S"]:
            best.update(weights=copy_weights(weights), S=score, M_est=m_est, K=k)
    return best


def train(X, y, X_test, y_test, p, output_path):
    # train many times with new seeds till time runs out, keep the best one
    Y = reshape_labels(y)
    Y_test = None if y_test is None else reshape_labels(y_test)
    X_sel, Y_sel = build_selection_set(X, Y, X_test, Y_test, p["seed"])
    budget_end = START_TIME + TIME_BUDGET
    best = None
    run = 0
    while True:
        remaining = budget_end - time.time()
        # not enough time left for another try
        if remaining < MIN_RUN_TIME and best is not None:
            break
        if remaining <= 5:
            break
        seed = p["seed"] + 1000 * run
        run_deadline = time.time() + min(p["max_time"], remaining)
        # give up early only if we already have a good model or enough time is left
        good_found = best is not None and not best["aborted"]
        allow_abort = good_found or remaining > 2.5 * p["max_time"]
        result = train_one_run(X, Y, X_sel, Y_sel, p, seed, run_deadline, allow_abort)
        if not result["aborted"]:
            polish_deadline = min(budget_end, run_deadline + 0.35 * p["max_time"])
            result = polish_weights(result, X, Y, X_sel, Y_sel, p, polish_deadline)
        # new best: save files right away so nothing is lost if killed
        if best is None or result["S"] < best["S"]:
            best = result
            save_weights(best["weights"], output_path)
            write_params(best, p, output_path)
        run += 1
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