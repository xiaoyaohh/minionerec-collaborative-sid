# Public study export: retained experiment logic; see NOTICE and docs/provenance.md.
import torch
from torch import nn
from torch.nn import functional as F
def _constrained_kmeans(*args, **kwargs):
    from k_means_constrained import KMeansConstrained
    return KMeansConstrained(*args, **kwargs)


def build_mlp(dims):
    layers = []
    for i in range(len(dims)-1):
        in_features = dims[i]
        out_features = dims[i+1]
        layer = nn.Linear(in_features,out_features)
        nn.init.xavier_normal_(layer.weight)
        nn.init.zeros_(layer.bias)
        layers.append(layer)
        if i < len(dims)-2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def nearest_quantize(z, codebook):
    z_square_sum = (z**2).sum(dim=1,keepdim=True)
    codebook_square_sum = (codebook**2).sum(dim=1,keepdim=True).t()
    distances = z_square_sum + codebook_square_sum - 2*z@codebook.t()
    indices = torch.argmin(distances, dim=1)
    quantized = codebook[indices]
    return {
        "distances": distances,
        "indices": indices,
        "quantized": quantized,
    }

def compute_diversity_loss(codebook, indices, positive_indices):
    selected_vectors = codebook[indices]
    logits = selected_vectors @ codebook.t()
    row_ids = torch.arange(indices.shape[0],device = codebook.device)
    logits[row_ids, indices] = -1e12
    loss = F.cross_entropy(logits,positive_indices)
    return loss

def sample_positive_indices(indices, code_groups):
    selected_ids = code_groups[indices]
    weights = selected_ids.unsqueeze(-1) == code_groups.unsqueeze(0)
    weights = weights.float()
    row_ids = torch.arange(indices.shape[0],device=weights.device,)
    weights[row_ids,indices] = 0.0
    positive_indices = torch.multinomial(weights, num_samples=1).squeeze(1)
    return positive_indices

@torch.no_grad()
def compute_sinkhorn_weights(
    distances,
    epsilon=0.003,
    n_iters=50,
):
    minimum = distances.min()
    maximum = distances.max()
    middle = (maximum + minimum) / 2
    amplitude = maximum - middle + 1e-5
    centered = (distances - middle) / amplitude
    weights = torch.exp(-centered.double() / epsilon)
    weights = weights / weights.sum()
    B, K = weights.shape
    weights = weights / weights.sum()
    for _ in range(n_iters):
        weights = (weights/ weights.sum(dim=1, keepdim=True)/ B)
        weights = (weights/ weights.sum(dim=0, keepdim=True)/ K)
    return weights * B

class VectorQuantizer(nn.Module):
    def __init__(
        self,
        n_codes=256,
        code_dim=32,
        commitment_weight=0.25,
        sinkhorn_epsilon=0.0,
        sinkhorn_iters=50,
    ):
        super().__init__()
        self.n_codes = n_codes
        self.code_dim = code_dim
        self.commitment_weight = commitment_weight
        self.embedding = nn.Embedding(self.n_codes,self.code_dim)
        nn.init.uniform_(self.embedding.weight,-1/n_codes,1/n_codes)
        self.sinkhorn_epsilon = sinkhorn_epsilon
        self.sinkhorn_iters = sinkhorn_iters
        

    def forward(self, z, use_sinkhorn=False):
        result = nearest_quantize(z,self.embedding.weight)
        q = result["quantized"]
        indices = result["indices"]
        distances = result["distances"]
        if use_sinkhorn  and self.sinkhorn_epsilon > 0:
            sinkhorn_weights = compute_sinkhorn_weights(distances,self.sinkhorn_epsilon,self.sinkhorn_iters)
            indices = sinkhorn_weights.argmax(dim=1)
            q = self.embedding.weight[indices]
        codebook_loss = F.mse_loss(q,z.detach())
        commitment_loss = F.mse_loss(z,q.detach())
        vq_loss = codebook_loss + self.commitment_weight * commitment_loss
        q_st = z + (q-z).detach()
        return {
            "quantized": q_st,
            "indices": indices,
            "vq_loss": vq_loss,
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
        }

class ResidualVectorQuantizer(nn.Module):
    def __init__(
        self,
        num_levels=3,
        n_codes=256,
        code_dim=32,
        commitment_weight=0.25,
        sinkhorn_epsilons=(0.0, 0.0, 0.003),
        sinkhorn_iters=50,
    ):
        super().__init__()
        self.num_levels = num_levels
        self.n_codes = n_codes
        self.code_dim = code_dim
        self.commitment_weight = commitment_weight
        self.sinkhorn_epsilons = sinkhorn_epsilons
        self.sinkhorn_iters = sinkhorn_iters
        if len(self.sinkhorn_epsilons) != self.num_levels:
            raise ValueError("每个量化层都需要一个Sinkhorn epsilon配置")
        self.layers = nn.ModuleList([
            VectorQuantizer(
                n_codes=n_codes,
                code_dim=code_dim,
                commitment_weight=commitment_weight,
                sinkhorn_epsilon=self.sinkhorn_epsilons[level],
                sinkhorn_iters=self.sinkhorn_iters,
            )
            for level in range(num_levels)
        ])
        
    def forward(self, z,use_sinkhorn=False):
        residual = z
        quantized = torch.zeros_like(z)
        indices_list = []
        vq_loss = 0.0
        for layer in self.layers:
            result = layer(residual, use_sinkhorn=use_sinkhorn)
            layer_quantized = result["quantized"]
            residual = residual - layer_quantized
            quantized += layer_quantized
            indices_list.append(result["indices"])
            vq_loss += result["vq_loss"]
        indices = torch.stack(indices_list,dim=1)
        return {
            "quantized": quantized,
            "indices": indices,
            "vq_loss": vq_loss/self.num_levels,
        }

class RQVAE(nn.Module):
    def __init__(
        self,
        in_dim=2560,
        hidden_dims=(256, 128, 64),
        code_dim=32,
        num_levels=3,
        n_codes=256,
        commitment_weight=0.25,
        sinkhorn_epsilons=(0.0, 0.0, 0.003),
        sinkhorn_iters=50,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.hidden_dims = hidden_dims
        self.code_dim = code_dim
        self.num_levels = num_levels
        self.n_codes = n_codes
        self.commitment_weight = commitment_weight
        self.encoder_dims = [self.in_dim] + list(self.hidden_dims) + [self.code_dim]
        self.encoder = build_mlp(self.encoder_dims)
        self.sinkhorn_epsilons = sinkhorn_epsilons
        self.sinkhorn_iters = sinkhorn_iters
        self.rq = ResidualVectorQuantizer(
            num_levels=self.num_levels,
            n_codes=self.n_codes,
            code_dim=self.code_dim,
            commitment_weight=self.commitment_weight,
            sinkhorn_epsilons=self.sinkhorn_epsilons,
            sinkhorn_iters=self.sinkhorn_iters,
        )
        self.decoder = build_mlp(self.encoder_dims[::-1])

    def forward(self, x,use_sinkhorn=False):
        encoded = self.encoder(x)
        result = self.rq(encoded, use_sinkhorn=use_sinkhorn)
        quantized = result["quantized"]
        indices = result["indices"]
        vq_loss = result["vq_loss"]
        reconstructed = self.decoder(quantized)
        return {
            "encoded": encoded,
            "quantized": quantized,
            "reconstructed": reconstructed,
            "indices": indices,
            "vq_loss": vq_loss,
        }
    
    @torch.no_grad()
    def initialize_codebooks(self, features, seed=42):
        residual = self.encoder(features)
        for level,layer in enumerate(self.rq.layers):
            centers = constrained_kmeans(residual,layer.n_codes,seed=seed+level)["centers"]
            layer.embedding.weight.copy_(centers)
            quantized = nearest_quantize(residual,layer.embedding.weight)["quantized"]
            residual = residual - quantized

def constrained_kmeans(data, n_codes, seed=42):
    data_np = data.detach().cpu().numpy()
    n_samples = data_np.shape[0]
    size_min = min(n_samples // (n_codes * 2), 50)
    size_max = size_min * 4
    kmeans_constrained = _constrained_kmeans(
        n_clusters = n_codes,
        size_min = size_min,
        size_max = size_max,
        n_init = 3,
        max_iter = 10,
        n_jobs = 1,
        random_state = seed, 
    )
    clusterer = kmeans_constrained.fit(data_np)
    centers = torch.tensor(
        clusterer.cluster_centers_,
        dtype=data.dtype,
        device=data.device,
    )
    labels = torch.tensor(
        clusterer.labels_,
        dtype=torch.long,
        device=data.device,
    )
    return {
        "labels": labels,
        "centers": centers
    }
