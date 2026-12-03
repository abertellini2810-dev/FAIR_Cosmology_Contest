import torch
import os
import dataHandling as DH
import splineNFArchitecture as NF

DATA_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/feature_saves/train"
OUTPUT_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/model_saves/model_params"

device = "cuda" if torch.cuda.is_available() else "cpu"

#LOAD DATA
ps = DH.load_tensor("power_spectrum_train.pt", DATA_DIR)
pc = DH.load_tensor("peaks_count_train.pt", DATA_DIR)
ms = DH.load_tensor("moments_train.pt", DATA_DIR)
hg = DH.load_tensor("histogram_train.pt", DATA_DIR)
mf = DH.load_tensor("minkowski_functionals_train.pt", DATA_DIR)
bs = DH.load_tensor("bispectrum_train.pt", DATA_DIR)

feature_blocks = {
    "power_spectrum": ps,
    "peak_counts": pc,
    "moments": ms,
    "histogram": hg,
    "minkowski": mf,
    "bispectrum": bs}

#FEATURE PROCESSING
X_train = DH.fit_preprocessing(feature_blocks, OUTPUT_DIR, variance=0.99).to(device)

dim_x = X_train.shape[1]

#Training MODEL
flow = NF.NormalizingFlow(dim_x, hidden_dim = 32, num_bins = 32, tail_bound = 5.0, partition_num = (dim_x // 3), num_layers = 4).to(device)

optimizer = torch.optim.Adam(flow.parameters(), lr = 2e-4, weight_decay = 1e-5)

batch_size = 1024
epochs = 1000

flow.train()

#I am copying what I did originally but will probably want to change some practices

for epoch in range(epochs):
    total_loss = 0.0

    permutation = torch.randperm(X_train.shape[0])

    for i in range(0, X_train.shape[0], batch_size):
        idx = permutation[i:i + batch_size]
        x = X_train[idx].to(device)
        log_prob = flow.log_prob(x)
        
        loss = -log_prob.mean()
        optimizer.zero_grad()
        loss.backward()

        torch.nn.utils.clip_grad_norm_(flow.parameters(),1.0)
        optimizer.step()
        total_loss += (loss.item() * x.shape[0])
    
    total_loss /= X_train.shape[0]

    if epoch % 10 == 0:
        print(f"Flow epoch {epoch:4d} | " f"NLL = {total_loss:.4f}")

torch.save({
    "model_state_dict": flow.state_dict(),
    "model_config": {
        "dim_x": dim_x,
        "hidden_dim": 32,
        "num_bins": 32,
        "tail_bound": 5.0,
        "partition_num": dim_x // 3,
        "num_layers": 4
    }
}, os.path.join(OUTPUT_DIR, "spline_flow.pt"))
