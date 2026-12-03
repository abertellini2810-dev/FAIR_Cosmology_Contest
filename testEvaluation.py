import torch
import numpy as np
import os
import math

import featureExtractionFunctions as fe
import dataHandling as DH
import splineNFArchitecture as NF

from torch.utils.data import DataLoader

DATA_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/raw_data"
INPUT_FEATURE_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/feature_saves/train"
MODEL_PARAMS_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/model_saves/model_params"
OUTPUT_FEATURES_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/feature_saves/test"
OUTPUT_MODEL_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/model_saves/model_output"

testDataset = DH.CosmologyTestDataset(
    data_dir = DATA_DIR,
    kappa_file = "WIDE12H_bin2_2arcmin_kappa_test_phase2_new_v2.npy",
    mask_file="WIDE12H_bin2_2arcmin_mask.npy")
testLoader = DataLoader(testDataset, batch_size = 32, shuffle = False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loaded data")

img_stats = torch.load(os.path.join(INPUT_FEATURE_DIR, "image_statistics.pt"), map_location = "cpu")
train_mean = img_stats["mean"]
train_std = img_stats["std"]

#CONSTANTS AND DEFINING VALUES

IMG_H = 1424
IMG_W = 176
nsamples = len(testDataset)

pixsize = 2.0
pixsize_radians = pixsize / 60 / 180 * np.pi

#Calculating mean and std of the dataset

observed_mask = testDataset.mask

#Power Spectrum

nbins_ps = 10
l_edge_ps = np.logspace(2,4, nbins_ps+1)
power_spectrum = torch.zeros(nsamples, nbins_ps, device = "cpu")

masks_fourier = fe.make_grid_PS(IMG_H, IMG_W, pixsize_radians, l_edge_ps, device)

#Peak Count
nbins_pc = 10
l_edge_pc = torch.linspace(-4,4, nbins_pc + 1, device = device)
peaks_count = torch.zeros(nsamples, nbins_pc+2, device = "cpu")

#Moments
moments = torch.zeros(nsamples, 4, device = "cpu")

#Histogram
nbins_hist = 20
val_range = [-3.0, 3.0] #Images are standardized so looking up to 3sig deviation
histogram = torch.zeros(nsamples, nbins_hist, device = "cpu")

#Minkowski Functionals
nbins_mf = 10
nus = np.linspace(-4,4,nbins_mf)
sigmas = [1.0, 2.0, 3.0]
mink_funcs = torch.zeros(nsamples, 3*len(nus)*len(sigmas), device = "cpu")

#Bispectrum
#Bispectrum needs no parameters because it uses the same masks as the power spectrum
triplets_bs = fe.bispectrum_triplets(masks_fourier, (IMG_H,IMG_W))
bispectrum = torch.zeros(nsamples, len(triplets_bs), device = "cpu")

print("Instantiated feature vectors. Beginning feature extraction.")

offset=0

for img in testLoader:
    B = img.shape[0]
    img = img.squeeze(1).to(device)
    img_standardized = fe.standardize(img, train_mean, train_std)

    PS = fe.power_spectrum(img, pixsize_radians, masks_fourier).cpu()
    power_spectrum[offset:offset+B, :] = PS

    PC = fe.peak_count(fe.gaussian_smooth(img_standardized, sigma=1.0), l_edge_pc, observed_mask).cpu()
    peaks_count[offset:offset+B, :] = PC

    Ms = fe.extract_moments(img, observed_mask).cpu()
    moments[offset:offset+B, :] = Ms

    Hists = fe.histogramCalc(img_standardized, nbins_hist, val_range, observed_mask).cpu()
    histogram[offset:offset+B, :] = Hists

    MF = fe.minkowski_functionals(img_standardized, nus, sigmas, observed_mask).cpu()
    mink_funcs[offset:offset+B, :] = MF

    BS = fe.bispectrum_calculate(img, masks_fourier, triplets_bs).cpu()
    bispectrum[offset:offset+B, :] = BS

    if offset % 320 == 0:
        print(f"Processed {offset}/{nsamples}")

    offset += B

print("Finished feature extraction. Saving.")

os.makedirs(OUTPUT_FEATURES_DIR, exist_ok=True)
torch.save(mink_funcs, os.path.join(OUTPUT_FEATURES_DIR, "minkowski_functionals_test.pt"))
torch.save(bispectrum, os.path.join(OUTPUT_FEATURES_DIR, "bispectrum_test.pt"))

#EVALUATING WITH THE MODEL

feature_blocks = {
    "power_spectrum": power_spectrum,
    "peak_counts": peaks_count,
    "moments": moments,
    "histogram": histogram,
    "minkowski": mink_funcs,
    "bispectrum": bispectrum
}

X_test = DH.apply_preprocessing(feature_blocks, MODEL_PARAMS_DIR)

assert torch.isfinite(X_test).all()

checkpoint = torch.load(
    os.path.join(MODEL_PARAMS_DIR, "spline_flow.pt"),
    map_location="cpu"
)

flow = NF.NormalizingFlow(**checkpoint["model_config"]).to(device)
flow.load_state_dict(checkpoint["model_state_dict"])
flow.eval()

assert X_test.shape[1] == checkpoint["model_config"]["dim_x"]

#Inference (using two different metrics


latent_scores = []
nll_scores = []

batch_size = 512

with torch.no_grad():
    for x in X_test.split(batch_size):
        x = x.to(device)

        z, log_det = flow(x)

        latent = (z**2).sum(dim=-1)

        log_pz = -0.5 * (z**2 + math.log(2*math.pi)).sum(dim=-1)

        nll = -(log_pz + log_det)

        latent_scores.append(latent.cpu())
        nll_scores.append(nll.cpu())

latent_scores = torch.cat(latent_scores).numpy()
nll_scores = torch.cat(nll_scores).numpy()

# SUBMISSION

os.makedirs(OUTPUT_MODEL_DIR, exist_ok=True)

DH.write_submission(latent_scores, "latent_distance", OUTPUT_MODEL_DIR)
DH.write_submission(nll_scores, "negative_log_likelihood", OUTPUT_MODEL_DIR)
