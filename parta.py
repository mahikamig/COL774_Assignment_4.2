##starting from neural_a.py

import sys
import os
import ast
import numpy as np


def read_params(param_path):
    with open(param_path) as f:
        lines = [ln.strip() for ln in f if ln.strip() != ""]
    return {
        "epochs":     int(lines[0]),
        "batch":      int(lines[1]),
        "arch":       list(ast.literal_eval(lines[2])),
        "lr_type":    int(lines[3]),
        "lr":         float(lines[4]),
        "act":        int(lines[5]),      # always 1 (tanh)
        "seed":       int(lines[6]),
        "lam_head":   float(lines[7]),
        "lam_hidden": float(lines[8]),
        "E_w":        int(lines[9]),
        "P":          int(lines[10]),
    }


def load_data(input_path):
    with np.load(os.path.join(input_path, "train.npz")) as f:
        X = f["x"].astype(np.float64)
        y = f["y"].astype(np.float64)
    return X, y


def save_weights(weights, output_path):
    os.makedirs(output_path, exist_ok=True)
    for l, W in enumerate(weights, start=1):
        np.save(os.path.join(output_path, f"w_{l}.npy"), W)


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


def reshape_labels(y):
    return y.reshape(-1, 1)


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


def update_weights(weights, grads, M, eta, epoch, p):
    L= len(weights)
    for l in range(L):
        weights[l] -= eta* (grads[l]* M[l])
        ##shrinkage has to take place here
        if epoch >= p["E_w"]:
            if l==L-1:
                lam = p["lam_head"]
            else:
                lam= p["lam_hidden"]
            c= np.float32(eta*lam)
            V= weights[l][1:]
            weights[l][1:]= np.sign(V)* np.maximum(np.abs(V)- c, np.float32(0))


def freeze_and_cascade(weights, M):
    ##freeze non bias weights simply
    ##some outgoing unit's weights becomes zero
    L= len(weights)
    for l in range(L):
        W_without_bias= weights[l][1:]
        M_without_bias= M[l][1:]
        M_without_bias[W_without_bias==0]=0
    for l in range(L-1, 0, -1):
        M_outwards= M[l][1:]
        dead= np.all(M_outwards==0, axis=1)
        weights[l-1][:, dead]= 0
        M[l-1][:, dead]= 0


def compute_trace_line(epoch, X, Y, weights, M, p, state):
    N= X.shape[0]
    P= p["P"]
    total_W= sum(W.size for W in weights)

    ##sv we need now
    ##yf<1
    As, Zs= forward_pass(X, weights)
    ##we need flat vector now 
    S= (Y* As[-1] <1).ravel()
    num_sv= int(np.sum(S))

    ##frozen enteries
    num_frozen = 0
    for m in M:
        num_frozen += int(np.sum(m == 0))

    ##first epoch is defined as >= E_w with fewer than 10% sv
    if state["e0"] is None and epoch >= p["E_w"] and 10 * num_sv < N:
        state["e0"] = epoch
        state["T"] = np.zeros(N, dtype=bool)
    if state["e0"] is None:
        touched_num = 0
    else:
        state["T"] |= S
        touched_num = int(np.sum(state["T"]))

    #remember this epoch's counts
    state["T_hist"][epoch] = touched_num
    state["frozen_hist"][epoch] = num_frozen

    stop=0
    ##use the criteria mentioned e>= e0+p
    if state["e0"] is not None and epoch >= state["e0"] + P:
        new_Ts= touched_num- state["T_hist"][epoch-P]
        new_fs= num_frozen- state["frozen_hist"][epoch-P]
        if 200* new_Ts < N and 200* new_fs < total_W:
            stop =1
    return f"{epoch} {num_sv} {touched_num} {num_frozen} {stop}"



def train(X, y, p, output_path):
    # now need to train the loop
    weights = initialize_weights(p["arch"], p["seed"])
    M = initialize_masks(weights)
    Y = reshape_labels(y)
    epochs = p["epochs"]
    batch = p["batch"]
    state = {"e0": None, "T": None, "T_hist": {}, "frozen_hist": {}}

    with open(os.path.join(output_path, "trace.txt"), "w") as trace_file:
        for e in range(1, epochs + 1):
            # get learning rate, constant within an epoch
            lr = learning_rate_for_epoch(p["lr"], p["lr_type"], e)
            # now we will do batch training, consecutive slices with no shuffling
            for t in range(0, X.shape[0], batch):
                curr_X = X[t:t + batch]
                # forward pass
                As, Zs = forward_pass(curr_X, weights)
                # backward pass
                grads = compute_gradients(weights, [add_bias_column(a) for a in As], Zs, As, Y[t:t + batch])
                # update weights
                update_weights(weights, grads, M, lr, e, p)
            # end of epoch
            if e >= p["E_w"]:
                freeze_and_cascade(weights, M)
            trace_file.write(compute_trace_line(e, X, Y, weights, M, p, state) + "\n")
    return weights


def main():
    if len(sys.argv) != 4:
        sys.exit(1)

    input_path = sys.argv[1]
    output_path = sys.argv[2]
    param_path = sys.argv[3]

    p = read_params(param_path)
    X, y = load_data(input_path)

    os.makedirs(output_path, exist_ok=True)
    weights = train(X, y, p, output_path)

    save_weights(weights, output_path)


if __name__ == "__main__":
    main()