import math
import torch
import numpy as np
import skimage as ski
import torch.nn.functional as F

from torch.utils.data import DataLoader


#We first define some auxiliary functions

def make_grid_PS(H, W, pixsize, kedge, device):
    #Returns DFT of signal size H/W with spacing in original coordinates of size d
    ky = 2 * np.pi * torch.fft.fftfreq(H, d = pixsize, device = device)
    kx = 2 * np.pi * torch.fft.fftfreq(W, d = pixsize, device = device)
    
    #Calculates de facto Cartesian product with a trick
    KY, KX = torch.meshgrid(ky, kx, indexing = "ij")

    #The rest basically converts the frequency (now in grid) into bins of equal norm
    k = torch.sqrt(KX**2 + KY**2) #**2 is elementwise squaring not actual matrix squaring!
    masks = []

    #zip iterates over multiple objects in parallel
    #This bins the ks with values in between two subsequent entries in kedge
    for low, high in zip(kedge[:-1], kedge[1:]):
        masks.append((k >= low) & (k < high))

    return masks

def compute_train_mean_std(dataset, batch_size = 32):
    loader = DataLoader(dataset, batch_size = batch_size, shuffle = False)

    mask = torch.from_numpy(dataset.mask).bool()

    total_sum = 0.0
    total_sq_sum = 0.0
    n = 0

    for batch in loader:
        #Training dataset returns (image, label, index)
        x = batch.squeeze(1)

        vals = x[:, mask]

        total_sum += vals.sum().item()
        total_sq_sum += (vals**2).sum().item()
        n += vals.numel()

    mean = total_sum / n
    std = (total_sq_sum / n - mean**2)**0.5

    return mean, std

def standardize(x, mean, std):
    return (x - mean) / std

def gaussian_smooth(x, sigma):
    if sigma == 0:
        return x

    radius = math.ceil(3*sigma)
    coords = torch.arange(-radius, radius+1, device = x.device, dtype=x.dtype)
    kernel = torch.exp(-0.5*(coords / sigma)**2)
    kernel = kernel / kernel.sum()

    y = x[:, None, :, :]

    y = F.pad(y, (radius, radius, 0, 0), mode="replicate") #Pads by repeating boundary pixels left and right
    y = F.conv2d(y, kernel.reshape(1,1,1,-1)) #Views kernel (N) as (1,1,1,N)
    y = F.pad(y, (0,0,radius,radius), mode = "replicate")
    y = F.conv2d(y, kernel.reshape(1,1,-1,1))

    return y[:,0]
    

#Now the actual functions

def power_spectrum(x, pixsize, masks):
    B, H, W = x.shape

    xk = torch.fft.fft2(x)
    xk2 = xk.abs() **2

    #Note that mask is Boolean so xk2[:,mask] has dimension B,N where N is how many ks there are with appropriate value
    #Thus mean over dim = 1 is what you want
    Pk = torch.stack([
        xk2[:, mask].mean(dim=1) for mask in masks
        ], dim = 1)

    #Normalizing
    Pk *= pixsize **2 / (H*W)

    return Pk

def peak_count(x, kedge, mask):
    B,H,W = x.shape
    nbins = len(kedge) - 1
    mask = torch.as_tensor(mask, device = x.device, dtype = torch.bool)

    #Sets the values outside of the actual cosmological field to -inf so as to not disturb the search for local maximum
    #Then adds a 4th channel to make use of max pooling
    x_pool = x.masked_fill(~mask[None, :, :], float("-inf"))
    x4 = x_pool[:, None]

    local_max = F.max_pool2d(x4, kernel_size = 3, stride = 1, padding = 1).squeeze(1) #In (x,y) returns max in 3x3 neighborhood of (x,y)
    is_peak = (x_pool == local_max) & mask[None, :, :]

    #Ignore image edges that might produce problems
    is_peak[:, 0, :] = False
    is_peak[:, -1, :] = False
    is_peak[:, :, 0] = False
    is_peak[:, :, -1] = False


    peak_values = x[is_peak]
    #Is_peak is boolean and batched, we need to recover the peak value per image in the batch

    kedge = torch.as_tensor(kedge, device = x.device)
    bin_id = torch.bucketize(peak_values, kedge, right=True) #Sorts peak_vals into buckets according to kedge

    #Old code discardded peaks not within kedge thresholds but I will keep them this time

    #To count peaks efficiently we use the following somewhat convoluted code
    batch_ids = torch.arange(B, device = x.device)[:, None, None].expand(B,H,W) #arange makes list (0...B-1)
    peak_batches = batch_ids[is_peak]
    flat_ids = peak_batches*(nbins + 2) + bin_id
    counts = torch.bincount(flat_ids, minlength = B*(nbins+2))
    return counts.reshape(B, nbins + 2)

def extract_moments(x, mask):
    mask = torch.as_tensor(mask, device = x.device, dtype=torch.bool)
    values = x[:, mask]
    
    m1 = values.mean(dim=1)
    m2 = values.var(dim = 1, unbiased=False)
    xc = values - m1[:,None]
    m3 = (xc**3).mean(dim=1)
    m4 = (xc**4).mean(dim=1)

    return torch.stack((m1, m2, m3, m4), dim=-1)

#I did not actually use multiscale moments so I will skip this.

def histogramCalc(x, nbins, val_range, mask):
    B,H,W = x.shape
    lo,hi = val_range
    features = []
    mask = torch.as_tensor(mask, device=x.device, dtype=torch.bool)

    #Somewhat less efficient code to be looping over imgs but much clearer and also not an obvious bottleneck
    for img in x:
        vals = img[mask]

        hist = torch.histc(vals.float(), bins = (nbins - 2), min = lo, max = hi)
        hist /= vals.numel()

        lower = (vals < lo).float().mean().reshape(1) #Observe that this is equivalent to the histc because (img < lo) is boolean so then doing mean over it is correct
        higher = (vals > hi).float().mean().reshape(1)

        features.append(torch.cat([lower, hist, higher]))

    return torch.stack(features)

#Note that this is not the same way I calculated Minkowski functionals for the competition (though should be equivalent mathematically)
#I used QuantimPy which is no longer supported

def minkowski_functionals(x, nus, sigmas, mask):
    features = []
    mask = torch.as_tensor(mask, device=x.device, dtype=torch.bool)

    for sigma in sigmas:
        blurred = gaussian_smooth(x, sigma)

        for nu in nus:
            threshold = (blurred >= nu) & mask[None, :, :]
            
            area = threshold.sum(dim=(1,2))
            
            p = F.pad(threshold, (1,1,1,1), value=False)

            horizontal = p[:, :-1, :] != p[:, 1:, :] #Compares two matrices with rightmost and leftmost rows removed: sees if two subsequent cells horizontally are different
            vertical = p[:, :, :-1] != p[:, :, 1:]

            perimeter = horizontal.sum(dim = (1,2)) + vertical.sum(dim=(1,2)) #Hor. vert are both binary masks

            #This is the implementation of an algorithm one finds online
            #Basically there is an easy formula that works by looking over 2x2 subregions

            a = p[:, :-1, :-1]
            b = p[:, :-1, 1:]
            c = p[:, 1:, :-1]
            d = p[:, 1:, 1:]

            n = a.int() + b.int() + c.int() + d.int() #The tensors are Boolean and summing them normally would be like OR

            n1 = (n == 1).sum(dim = (1,2))
            n3 = (n == 3).sum(dim = (1,2))
            nd = (a & d & ~b & ~c).sum(dim = (1,2)) + (~a & ~d & b & c).sum(dim=(1,2))

            chi = (n1 - n3 - 2 * nd) // 4

            features.append(torch.stack([area, perimeter, chi], dim=1).to(x.dtype))

    return torch.cat(features, dim=1)




#Calculating the actual bispectrum would be prohibitively expensive
#Thus we estimate it following eg Watkinson et al (2017)
#This assumes that the x are isotropic and homogeneous which is generally assumed in literature theoretically
#This can fail in practice (noise, masks)...but I will use the estimator anyway

#def bispectrum_estimator(x, masks):
#    #Get masks using the same make_grid_PS function
#    #This returns a Fourier basis which I am assuming gets passed when the function is called
#    #Calculate the norm of the wavevectors
#    #Construct side length bins
#    #B(I1,I2,I3) (I_j bins) is proportional to under certain conditions:
#    #(Sum over all coordinates HxW of f1(x)f2(x)f3(x) where f_i is the IDFT of bin indicator times image DFT)
#    #Over (Sum of coordinates of products of the IDFT of the indicator functions)
#
#    #One note: this code can produce aliasing given the fact that the math relies on modular equalities and should be fixed eventually
#
#    B,H,W = x.shape
#    device = x.device
#
#    nbins = len(masks)
#
#    x_hat = torch.fft.fft2(x, dim=(-2,-1))
#
#    features = []
#
#    f = []
#    g = []
#
#    for mask in masks:
#        f.append(torch.fft.ifft2(x_hat * mask, dim = (-2,-1)).real)
#        g.append(torch.fft.ifft2(mask.to(torch.float64),dim=(-2,-1)).real)
#
#    f = torch.stack(f, dim = 1)
#    g = torch.stack(g, dim = 1)
#
#    for i in range(nbins):
#        for j in range(i,nbins):
#            for k in range(j,nbins):
#                numerator = (f[:,i]*f[:,j]*f[:,k]).mean(dim=(-2,-1))
#                denominator = (g[i]*g[j]*g[k]).mean(dim=(-2,-1))
#
#                #Modulo numerical errors the denominator should be the count of all admissible triangles for given triplet
#                #This can be zero so this is what is calculated here so to avoid that error and skip dividing
#                #Since this M depends on the mask and not the individual image, this poses no concern for subsequent ML
#                M = torch.round(denominator * (H*W)**3)
#
#                if M > 0:
#                    features.append(numerator/denominator)
#
#    features = torch.stack(features, dim = 1)
#
#    return features.to(x.dtype)

#Above is an easy to follow implementation of the bispectrum but for practical purposes I will be splitting it into two functions
#The first calculates the admissible triples, only once, and the second only calculates the numerator
#The denominator also matters for the actual bispectrum but is independent of the image so for anomaly detection this is fine

def bispectrum_triplets(masks,img_dimensions):
    H,W = img_dimensions
    triplets = []
    nbins = len(masks)
    iffts = []

    for mask in masks:
        iffts.append(torch.fft.ifft2(mask.to(torch.float64),dim=(-2,-1)).real)

    iffts = torch.stack(iffts, dim=0)

    for i in range(nbins):
        for j in range(i,nbins):
            for k in range(j,nbins):
                M = (iffts[i]*iffts[j]*iffts[k]).mean(dim=(-2,-1))
                M = torch.round(M * (H*W)**3)

                if M > 0:
                    triplets.append((i,j,k))

    return triplets

def bispectrum_calculate(x,masks,admissible_triplets):
    nbins = len(masks)
    B,H,W = x.shape
    features = []
    f = []

    x_hat = torch.fft.fft2(x, dim=(-2,-1))

    for mask in masks:
        f.append(torch.fft.ifft2(x_hat * mask, dim = (-2,-1)).real)
    
    f = torch.stack(f, dim=1)

    for (i,j,k) in admissible_triplets:
        numerator = (f[:,i]*f[:,j]*f[:,k]).mean(dim=(-2,-1))
        features.append(numerator)

    return torch.stack(features, dim=1)
