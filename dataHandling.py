import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, random_split, Subset

#The images are really big and do not fit in my memory
#Thus we use these loading functions to put only the images we need in memory

class CosmologyDataset(Dataset):
    def __init__(self, data_dir, kappa_file, mask_file, label_file = None, add_noise = False, transform = None, returnIndex = False, returnLabels = False):
        
        self.n_cosmo = 101
        self.n_sys = 256
        self.image_shape = (1424, 176)
        self.ng = 30
        self.pixsize = 2.0
        
        self.add_noise = add_noise
        self.transform = transform
        self.returnIndex = returnIndex

        self.data_dir = data_dir
        self.mask = np.load(os.path.join(data_dir, mask_file)).astype(bool)
        #mmap_mode selects loading in disk rather than memory
        self.kappa = np.load(os.path.join(data_dir, kappa_file), mmap_mode = "r")

        if label_file is not None:
            self.labels = np.load(os.path.join(data_dir, label_file), mmap_mode = "r")
            self.returnLabels = returnLabels
        else:
            self.labels = None
            self.returnLabels = False

    def __len__(self):
        return self.n_cosmo * self.n_sys

    def __getitem__(self, idx):

        #The natural structure for this dataset is a two-ple but idx must be an integer
        #Thus we need to do a bit of modular arithmetic to properly access the images

        #AM I USING THE CORRECT CONVENTION THOUGH? DOUBLE CHECK WITH THE ACTUAL DATA!!!

        cosmo_idx = idx // self.n_sys
        sys_idx = idx % self.n_sys

        #To construct the image
        image = np.zeros(self.image_shape, dtype=np.float32)
        image[self.mask] = self.kappa[cosmo_idx, sys_idx]

        #Adding noise using the formula from the white paper
        if self.add_noise:
            sigma = (0.4 / np.sqrt(2 * self.ng * self.pixsize**2))
            rng = np.random.RandomState(31415 + idx)
            noise = rng.normal(0, sigma, self.image_shape).astype(np.float32)
            image += noise * self.mask

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).unsqueeze(0)

        index = (cosmo_idx, sys_idx)

        if self.returnLabels and self.returnIndex:
            label = np.asarray(self.labels[cosmo_idx, sys_idx], dtype = np.float32)
            return image, torch.from_numpy(label), index

        if self.returnLabels:
            label = np.asarray(self.labels[cosmo_idx, sys_idx], dtype = np.float32)
            return image, torch.from_numpy(label)

        if self.returnIndex:
            return image, index

        return image


#This follows the same motivation as before but since the test dataset is much simpler, this class is too!
class CosmologyTestDataset(Dataset):
    def __init__(self, data_dir, kappa_file, mask_file, transform = None):
        self.image_shape = (1424, 176)
        self.transform = transform
        self.mask = np.load(os.path.join(data_dir, mask_file)).astype(bool)
        self.kappa = np.load(os.path.join(data_dir, kappa_file), mmap_mode="r")

    def __len__(self):
        return len(self.kappa)

    def __getitem__(self, idx):
        image = np.zeros(self.image_shape, dtype=np.float32)
        image[self.mask] = self.kappa[idx]

        if self.transform is not None:
            image = self.transform(image)
        else:
            image = torch.from_numpy(image).unsqueeze(0)

        return image

#For preprocessing in training
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import joblib

def fit_preprocessing(feature_blocks, directory, variance=0.99):
    transformations = {}
    processed = []

    #Blockwise PCA so that one feature does not dominate the others
    for name, features in feature_blocks.items():
        assert torch.isfinite(features).all(), name

        if not (features.std(dim=0) > 0).any():
            raise ValueError(f"Entirely constant block: {name}")

        scaler = StandardScaler()
        features = scaler.fit_transform(features.double().numpy())

        pca = PCA(n_components=variance, whiten=True)
        features = pca.fit_transform(features)

        assert np.isfinite(features).all(), name

        transformations[name] = (scaler, pca)
        processed.append(torch.from_numpy(features).float())

        print(f"{name}: retained {pca.n_components_} components")

    joblib.dump(transformations, os.path.join(directory, "preprocessing.pkl"))

    return torch.cat(processed, dim=1)

#This is for the test, to reapply the transformations defined in the above function
def apply_preprocessing(feature_blocks, directory):
    transformations = joblib.load(os.path.join(directory, "preprocessing.pkl"))
    processed = []

    for name, (scaler, pca) in transformations.items():

        features = feature_blocks[name].numpy()
        features = scaler.transform(features)
        features = pca.transform(features)

        processed.append(torch.from_numpy(features).float())

    return torch.cat(processed, dim=1)

def load_tensor(file_name, directory):
    x = torch.load(os.path.join(directory, file_name), map_location="cpu").float()
    x = x.reshape(x.shape[0], -1)
    return x

import json
import zipfile
def write_submission(scores, file_name, directory):
    os.makedirs(directory, exist_ok=True)
    scores = np.asarray(scores, dtype=np.float64)
    submission = {"ood_scores": scores.tolist()}

    zip_path = os.path.join(directory, f"submission_{file_name}.zip")

    with zipfile.ZipFile(zip_path, "w", compression = zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("result.json", json.dumps(submission))

    print("Saved:", zip_path)


