import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import math

#Normalizing flows learn a map between distributions by composing multiple invertible functions (with calculatable Jacobians)
#The family of functions I will use are splines, so the next step will be defining them in code
#This will be mostly following Durkan et al's Neural Spline Flow (2019)


def rational_quadratic_spline(x, x_knots, y_knots, derivatives, tail_bound):
    #x should be a Bx(D-d) tensor and the knots Bx(D-d)x(K+1) tensors
    #It should then output S(x) and logS'(x) for each coord x (so we are evaluating Bx(D-d) different splines!!
    #Here we suppose that the inputs are valid and we implement as Appendix A in Durkan

    w = x_knots[..., 1:]-x_knots[..., :-1]
    s = (y_knots[..., 1:]-y_knots[..., :-1]) / w

    in_bounds_mask = (x>=-1*tail_bound) & (x<=tail_bound)
    inb_x = x[in_bounds_mask]

    #Masking turns these tensor from BxD-dxT to LxK or K+1
    x_knots = x_knots[in_bounds_mask]
    y_knots = y_knots[in_bounds_mask]
    derivatives = derivatives[in_bounds_mask]
    w = w[in_bounds_mask]
    s = s[in_bounds_mask]

    #idx has length L for second coord but varying from 0 until K+1, r for first up to L
    idx = torch.searchsorted(x_knots, inb_x.unsqueeze(-1)).squeeze(1) #Given the different dimension of the two tensors
    idx = idx.clamp(1, x_knots.shape[-1] - 1) #Since searchsorted places index to the left, if val[i]=-tail_bound it would get assigned 0, problem so clamp instead and set it to 1
    r = torch.arange(inb_x.shape[0], device = x.device)

    xi = (inb_x-x_knots[r,idx-1])/w[r,idx-1]

    alpha = (y_knots[r, idx]-y_knots[r, idx-1]) * (s[r,idx-1]*xi**2 + derivatives[r,idx-1]*xi*(1 - xi))
    beta = s[r, idx-1] + (derivatives[r, idx] + derivatives[r, idx-1] - 2 * s[r, idx-1])*xi*(1-xi)
    g = y_knots[r,idx-1] + alpha / beta

    alpha_prime = (derivatives[r,idx]*xi**2 + 2*s[r,idx-1]*xi*(1-xi)+derivatives[r,idx-1]*(1-xi)**2)
    log_g_prime = 2*torch.log(s[r,idx-1]) + torch.log(alpha_prime) - 2*torch.log(beta)

    output = x.clone()
    output_der = torch.zeros_like(x)
    output[in_bounds_mask] = g
    output_der[in_bounds_mask] = log_g_prime

    return output, output_der

#The inputs of the above function are supposed to be "correct"
#So here we make a function to make correct parameters
#The parameter should be of length (D-d)*(3K-1)
#eps is a minimum bound so that the model doesn't degenerate numerically

def normalize_parameters(parameters, tail_bound, eps = 1e-3):
    #Parameters should be of the form (B,D-d,3K-1)
    K = (parameters.shape[-1]+1) // 3
    widths = parameters[..., :K]
    heights = parameters[..., K:2*K]
    deltas = parameters[..., 2*K:]

    #Widths and heights must sum to 2B so add eps to each one and then subtract K*eps to balance out the tail_bound part
    widths = eps + (2*tail_bound-K*eps)*F.softmax(widths, dim = -1)
    heights = eps + (2*tail_bound-K*eps)*F.softmax(heights, dim = -1)

    #The pad adds an extra zero so that the first coord is -B
    #cumsum is cumulative sum
    x_knots = F.pad(torch.cumsum(widths, dim=-1), (1,0)) - tail_bound
    y_knots = F.pad(torch.cumsum(heights, dim=-1), (1,0)) - tail_bound

    #Make sure that the condition is enforced (avoids floating point and rounding errors)
    x_knots[...,-1] = tail_bound
    y_knots[...,-1] = tail_bound
    
    #Only constraint here is padding with 1, so eps is added on all points to ensure positive derivative
    derivatives = F.pad(eps + F.softplus(deltas), (1,1), value = 1.0)

    return x_knots, y_knots, derivatives

class SplineCouplingLayer(nn.Module):

    def __init__(self, dim_x, hidden_dim, num_bins, tail_bound, partition_num, eps = 1e-3):
        super().__init__()

        self.dim = dim_x #D
        self.hidden_dim = hidden_dim
        self.num_bins = num_bins #K from above
        self.tail_bound = tail_bound
        self.partition_num = partition_num #d from above
        self.eps = eps

        input_dim = self.partition_num
        output_dim = (3*self.num_bins-1)*(self.dim-self.partition_num)

        self.NNforParams = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, output_dim)
        )
        
        #This initializes the NNforParams to be the identity (better for training)
        #Heights and width need to be zero (the first two of the bias [:,:2*self.partition_num]
        #We single out the last bit in that way (the derivatives) so that, again, NNforParams initialized to be identity

        nn.init.zeros_(self.NNforParams[-1].weight)
        nn.init.zeros_(self.NNforParams[-1].bias)

        with torch.no_grad():
            bias = self.NNforParams[-1].bias.reshape(self.dim - self.partition_num, 3*self.num_bins-1)
            bias[:, 2*self.num_bins:] = math.log(math.expm1(1.0-self.eps))

    def forward(self, x):
        #Assuming x is BxD
        x_conditioning = x[...,:self.partition_num]
        x_transformed = x[...,self.partition_num:]

        params = self.NNforParams(x_conditioning) #2 dim BxY
        params = params.reshape(x.shape[0], self.dim-self.partition_num, 3*self.num_bins-1) #Correct dimensions

        x_knot, y_knot, ders = normalize_parameters(params, self.tail_bound, self.eps)
    
        spline, spline_prime = rational_quadratic_spline(x_transformed, x_knot, y_knot, ders, self.tail_bound)

        y = torch.cat((x_conditioning, spline), dim=-1)
        log_det_Jacobian = spline_prime.sum(dim=-1)

        return y, log_det_Jacobian

class NormalizingFlow(nn.Module):

    def __init__(self, dim_x, hidden_dim, num_bins, tail_bound, partition_num, num_layers):
        super().__init__()

        self.dim_x = dim_x
        self.hidden_dim = hidden_dim
        self.num_bins = num_bins
        self.tail_bound = tail_bound
        self.partition_num = partition_num
        self.num_layers = num_layers

        self.flowLayers = nn.ModuleList()

        for i in range(num_layers):
            self.flowLayers.append(SplineCouplingLayer(dim_x, hidden_dim, num_bins, tail_bound, partition_num))

    def forward(self, x):
        log_det = torch.zeros(x.shape[0], device = x.device, dtype = x.dtype)
        shift = self.dim_x - self.partition_num

        for layer in self.flowLayers:
            x, log_det_update = layer(x)
            log_det += log_det_update
            
            #Permute x coords (since below we slice). Permutations have det 1 so no need to factor into Jacobian
            x = torch.roll(x, shifts = shift, dims=-1)

        return x, log_det

    def log_prob(self, x):
        z, log_det = self.forward(x)

        #x gets transformed into z~N(0,1) so we have a closed form for the density
        log_pz = -0.5 * (z**2 + math.log(2*math.pi)).sum(dim=-1)

        return log_pz + log_det
