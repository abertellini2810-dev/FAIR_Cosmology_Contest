import torch
import numpy as np
import os

import featureExtractionFunctions as fe
from dataHandling import CosmologyDataset
from torch.utils.data import DataLoader

DATA_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/raw_data"
OUTPUT_DIR = "/home/alexander/Projects/FAIRUniverseRefactored/feature_saves/train"

trainDataset = CosmologyDataset(
    data_dir = DATA_DIR,
    kappa_file = "WIDE12H_bin2_2arcmin_kappa_newrealization.npy",
    mask_file = "WIDE12H_bin2_2arcmin_mask.npy",
    label_file = "label_newrealization.npy",
    add_noise = True)
trainLoader = DataLoader(trainDataset, batch_size = 32, shuffle = False)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loaded data")

#CONSTANTS AND DEFINING VALUES

#I think it would be best to make an object with all the constants at the beginning
#Rather than making a lot of variables as they are needed

IMG_H = 1424
IMG_W = 176
nsamples = len(trainDataset)

pixsize = 2.0
pixsize_radians = pixsize / 60 / 180 * np.pi

#Calculating mean and std of the dataset
train_mean, train_std = fe.compute_train_mean_std(trainDataset)

observed_mask = trainDataset.mask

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

for img in trainLoader:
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

os.makedirs(OUTPUT_DIR, exist_ok=True)
torch.save({
    "mean": train_mean,
    "std": train_std
}, os.path.join(OUTPUT_DIR, "image_statistics.pt"))
torch.save(power_spectrum, os.path.join(OUTPUT_DIR, "power_spectrum_train.pt"))
torch.save(peaks_count, os.path.join(OUTPUT_DIR, "peaks_count_train.pt"))
torch.save(moments, os.path.join(OUTPUT_DIR, "moments_train.pt"))
torch.save(histogram, os.path.join(OUTPUT_DIR, "histogram_train.pt"))
torch.save(mink_funcs, os.path.join(OUTPUT_DIR, "minkowski_functionals_train.pt"))
torch.save(bispectrum, os.path.join(OUTPUT_DIR, "bispectrum_train.pt"))
