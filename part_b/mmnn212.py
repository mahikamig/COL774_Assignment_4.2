import sys
import os
import time
import numpy as np

def main():
    start_time = time.time()
    
    if len(sys.argv) != 3:
        print("Usage: python mmnn_b.py <input_path> <output_path>")
        sys.exit(1)
        
    input_path = sys.argv[1]
    output_path = sys.argv[2]
    
    # Baseline hyperparameters tuned for sparse competitive performance
# Tuned hyperparameters for aggressive sparsity
    epochs = 80             # Increased to allow more time to stabilize after pruning
    batch_size = 128        # Larger batch size speeds up epochs to stay well under the 10-min limit
    architecture = [10, 48, 24, 1] # Narrower network caps the maximum possible K (1,729 total weights)
    lr_type = 1             # Adaptive
    eta_0 = 1.5             # Slightly higher initial learning rate for faster early convergence
    hidden_act = 1          # tanh (mandatory)
    seed = 42
    lam_head = 0.003        # Increased penalty to force more SVM head weights to 0
    lam_hidden = 0.0002     # Increased penalty to prune more hidden features
    E_w = 20                # Delayed warm-up to let the narrower network learn features first
    P = 5                   # Increased patience

    np.random.seed(seed)

    # Load data
    with np.load(os.path.join(input_path, "train.npz")) as f:
        X_train = f["x"].astype(np.float64)
        y_train = f["y"].astype(np.float64)
        
    N, d_0 = X_train.shape
    L = len(architecture) - 1

    # Initialize weights using Xavier (float32)
    W = []
    for l in range(L):
        m, n = architecture[l], architecture[l+1]
        w_init = np.random.normal(0, 1, (m+1, n)) * np.sqrt(2 / (m + 1 + n))
        W.append(np.float32(w_init))
        
    M = [np.ones_like(w) for w in W] # Masks: 1 = trainable, 0 = frozen

    for epoch in range(1, epochs + 1):
        # Time limit guard: abort training gracefully before the 10-minute kill
        if time.time() - start_time > 540: 
            break
            
        eta = eta_0 if lr_type == 0 else eta_0 / np.sqrt(epoch)

        # Shuffle training data (permitted for part b)
        indices = np.arange(N)
        np.random.shuffle(indices)
        X_train_shuf = X_train[indices]
        y_train_shuf = y_train[indices]

        for start_idx in range(0, N, batch_size):
            end_idx = min(start_idx + batch_size, N)
            X_batch = X_train_shuf[start_idx:end_idx]
            y_batch = y_train_shuf[start_idx:end_idx].reshape(-1, 1)
            n = X_batch.shape[0]

            # 1. Forward Pass
            A = [X_batch]
            Z = []
            for l in range(L):
                A_prev_with_bias = np.hstack([np.ones((n, 1)), A[-1]])
                Z_l = A_prev_with_bias @ W[l]
                Z.append(Z_l)
                if l < L - 1:
                    A.append(np.tanh(Z_l))
                else:
                    A.append(Z_l) # Output unit has no activation

            f = A[-1]

            # 2. Output Error (Hinge Loss)
            s = (y_batch * f < 1).astype(np.float64)
            delta = -y_batch * s / n

            # 3. Backward Pass & 4. Update
            for l in range(L - 1, -1, -1):
                A_prev_with_bias = np.hstack([np.ones((n, 1)), A[l]])
                G_l = A_prev_with_bias.T @ delta

                if l > 0:
                    W_tilde = W[l][1:, :]
                    g_prime = 1 - A[l]**2
                    delta_prev = (delta @ W_tilde.T) * g_prime
                else:
                    delta_prev = None

                # Masked gradient update (in place)
                W[l] -= np.float32(eta * (G_l * M[l]))

                # Shrink constraints after warm-up phase
                if epoch >= E_w:
                    lam = lam_head if l == L - 1 else lam_hidden
                    c = np.float32(eta * lam)
                    V = W[l][1:, :] # non-bias rows view
                    W[l][1:, :] = np.sign(V) * np.maximum(np.abs(V) - c, np.float32(0))

                delta = delta_prev

        # End of Epoch: Freeze exactly zero weights & Cascade Backwards
        if epoch >= E_w:
            for l in range(L):
                M[l][1:] = np.where(W[l][1:] == 0, 0, M[l][1:])
                
            for l in range(L - 1, 0, -1):
                dead = np.all(M[l][1:] == 0, axis=1) # all outgoing weights frozen
                W[l-1][:, dead] = 0                  # zero incoming weights and bias
                M[l-1][:, dead] = 0

    # Write Outputs
    os.makedirs(output_path, exist_ok=True)
    
    # Save weight matrices
    for l in range(L):
        np.save(os.path.join(output_path, f"w_{l+1}.npy"), W[l])
        
    # Save parameter configuration
    params_list = [
        str(epochs), 
        str(batch_size), 
        str(architecture).replace(" ", ""), 
        str(lr_type), 
        str(eta_0), 
        str(hidden_act), 
        str(seed), 
        str(lam_head), 
        str(lam_hidden), 
        str(E_w), 
        str(P)
    ]
    with open(os.path.join(output_path, "my_params.txt"), "w") as param_file:
        param_file.write("\n".join(params_list) + "\n")

if __name__ == "__main__":
    main()