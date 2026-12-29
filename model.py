import torch
import torch.nn as nn
import math
from einops import einsum

class Linear(nn.Module):
    def __init__(self, in_features, out_features, device=None, dtype=None):
        super().__init__()
        #as we are initiating it with trunc_normal so .empty is cheaper than filling with .zeros!
        self.weight = nn.Parameter(torch.empty(out_features, in_features, device=device, dtype=dtype))  
        std = math.sqrt(2/(in_features + out_features))
        nn.init.trunc_normal_(self.weight, mean=0, std=std, a=-3*std, b=3*std)

    def forward(self, x):
        y = x @ self.weight.T
        return y


class Embedding(nn.Module):
    def __init__(self, num_embeddings, embedding_dim, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(num_embeddings, embedding_dim, device=device, dtype=dtype))
        nn.init.trunc_normal_(self.weight, mean=0, std=1, a=-3, b=3)

    def forward(self, token_ids):
        lookup_table = self.weight[token_ids] 
        #indexing the (num_embeddings, embedding_dim) table with token IDs of shape (...) yields (..., embedding_dim) — e.g. (batch, seq) → (batch, seq, embedding_dim)
        assert lookup_table.shape[-1] == self.weight.shape[-1]
        return lookup_table


class RMSNorm(nn.Module):
    def __init__(self, d_model, eps: float=1e-5, device=None, dtype=None):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d_model, device=device, dtype=dtype))   #the gain parameter and we initializing it with ones
        self.eps = eps
    
    def forward(self, x):
        x_dtype = x.dtype
        x = x.to(torch.float32)
        # RMS(a) = sqrt(mean(a_i^2, dim=-1) + eps); RMSNorm(a) = (a / RMS(a)) * weight
        result = x / torch.sqrt(torch.mean(x**2,dim=-1, keepdim=True) + self.eps) * self.weight  # mean(x^2, dim=-1) is (1/d_model) * Σ x_i^2, i.e. the mean square inside RMS
        return result.to(x_dtype)


def silu(x):
    return x * torch.sigmoid(x) # sigmoid -> (1 / (1 + torch.exp(-x)))


class SwiGLU(nn.Module):
    def __init__(self, d_model, d_ff, device=None, dtype=None):
        super().__init__()
        self.w1 = Linear(d_model, d_ff, device, dtype)
        self.w3 = Linear(d_model, d_ff, device, dtype)  # the V gate for GLU
        self.w2 = Linear(d_ff, d_model, device, dtype)

    def forward(self, x):   #x(... d_model)
        result = self.w2((silu(self.w1(x)) * self.w3(x)))
        return result


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        pass


def softmax(x, dim):  
    # as exp(x) can become inf for large values, we will subtract largest value of x from all elements of x
    shifted = x - x.max(dim=dim, keepdim=True).values
    return torch.exp(shifted) / torch.sum(torch.exp(shifted), dim=dim, keepdim=True)


def scaled_dot_product_attention(Q, K, V, mask=None):
    scores = einsum(Q, K, "... queries d_k, ... keys d_k -> ... queries keys") / math.sqrt(K.shape[-1])
    if mask is not None:
        masked_attn = torch.masked_fill(scores, ~mask, float('-inf')) # ~ means when mask is not true
        attn = softmax(masked_attn, dim=-1) @ V
    else: attn = softmax(scores, dim=-1) @ V
    return attn