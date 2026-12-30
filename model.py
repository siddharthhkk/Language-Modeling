import torch
import torch.nn as nn
import math
from einops import einsum, rearrange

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
        result = self.w2((silu(self.w1(x)) * self.w3(x))) #FFN
        return result


class RotaryPositionalEmbedding(nn.Module):
    def __init__(self, theta, d_k, max_seq_len, device=None):
        super().__init__()
        # For pair index k = 0, ..., d_k/2 - 1 and position i = 0, ..., max_seq_len - 1:
        #   - Exponent: p_k = 2k / d_k
        #   - Frequency/denominator: f_k = Θ^(2k/d_k) (equivalently Θ^(-2k/d_k) is the multiplier)
        #   - Angle: θ_{i,k} = i / Θ^(2k/d_k) = i · Θ^(-2k/d_k)
        # The two stored tables are (max_seq_len, d_k/2):
        #   - C[i, k] = cos(θ_{i,k})
        #   - S[i, k] = sin(θ_{i,k})
        assert d_k % 2 == 0
        positions = torch.arange(0, max_seq_len, device=device).unsqueeze(1)   #from (max_seq_len) to (max_seq_len, 1)
        pairs = torch.arange(0, d_k // 2, device=device, dtype=torch.float32).unsqueeze(0)    #from (d_k//2) to (1, d_k//2)
        denom_row = theta ** ((pairs * 2) / d_k)  # (1, d_k // 2)
        # one row per token position i, one column per rotation pair k
        angle_grid = positions / denom_row   # (max_seq_len, d_k//2)
        cos_grid = torch.cos(angle_grid)
        sin_grid = torch.sin(angle_grid)
        self.register_buffer("cos", cos_grid, persistent=False)   # persistent=False means won't be saved alongside parameters
        self.register_buffer("sin", sin_grid, persistent=False)
        

    def forward(self, x, token_positions):  #x(... sequence_length d_k) and token_positions(... sequence_length)
        # x'_{2k} = x_{2k} · C[i,k] - x_{2k+1} · S[i,k]
        # x'_{2k+1} = x_{2k} · S[i,k] + x_{2k+1} · C[i,k]
        cos_pos = self.cos[token_positions]
        sin_pos = self.sin[token_positions]
        x_even = x[..., 0::2]  # (... seq, d_k//2) as just taking the even indices of last dim.
        x_odd = x[..., 1::2]   # same just takes the odd indices of last dim d_k
        out_even = x_even * cos_pos - x_odd * sin_pos
        out_odd = x_even * sin_pos + x_odd * cos_pos
        out = torch.stack([out_even, out_odd], dim=-1)  #stacks up even and odd out from (... seq d_k//2) to (... seq, d_k//2, 2)
        return torch.reshape(out, x.shape)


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


class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model, num_heads, max_seq_len=None, theta=None, device=None, dtype=None):
        super().__init__()
        assert d_model % num_heads == 0 
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_head = d_model // num_heads # d_k == d_head == d_k
        self.q_proj = Linear(d_model, d_model, device, dtype)
        self.k_proj = Linear(d_model, d_model, device, dtype)
        self.v_proj = Linear(d_model, d_model, device, dtype)
        self.output_proj = Linear(d_model, d_model, device, dtype)
        if max_seq_len is not None and theta is not None:
            self.rope = RotaryPositionalEmbedding(theta, self.d_head, max_seq_len, device=device)
        else: self.rope=None

    def forward(self, x, token_positions=None): #x(... seq d_model), token_positions(... seq)
        q = self.q_proj(x)
        k = self.k_proj(x)
        v = self.v_proj(x) # qkv now has (... seq d_model)
        # now d_model -> (h d) and then rerrange it to h seq d so that we can pass correct (..., queries/keys/values, d_k) to self attention
        q = rearrange(q, "... seq (h d) -> ... h seq d", h=self.num_heads) #d=self.d_head is not needed as its the remaining one so einops does it!
        k = rearrange(k, "... seq (h d) -> ... h seq d", h=self.num_heads) #h*d= d_model
        v = rearrange(v, "... seq (h d) -> ... h seq d", h=self.num_heads)

        if self.rope is not None:
            positions = torch.arange(x.shape[-2], device=x.device) if token_positions is None else token_positions
            q = self.rope(q, positions)
            k = self.rope(k, positions)

        causal_mask = torch.tril(torch.ones((x.shape[-2], x.shape[-2]), dtype=torch.bool, device=x.device))
        attn = scaled_dot_product_attention(q, k, v, mask=causal_mask) #(... h, seq, d)
        merged = rearrange(attn, "... h seq d -> ... seq (h d)", h=self.num_heads)
        output = self.output_proj(merged)
        return output


class TransformerBlock(nn.Module):
    def __init__(self, d_model, num_heads, d_ff, max_seq_len=None, theta=None, device=None, dtype=None):
        super().__init__()
        self.attn = MultiHeadSelfAttention(d_model, num_heads, max_seq_len, theta, device, dtype)
        self.ln1 = RMSNorm(d_model, device=device, dtype=dtype)
        self.ffn = SwiGLU(d_model, d_ff, device, dtype)
        self.ln2 = RMSNorm(d_model, device=device, dtype=dtype)

    def forward(self, x):
        y = x + self.attn(self.ln1(x))    # normalize the branch input, not the residual stream itself;
        out = y + self.ffn(self.ln2(y))
        return out


class TransformerLM(nn.Module):
    def __init__(self, vocab_size, context_length, d_model, num_layers, num_heads, d_ff, rope_theta, device, dtype):
        super().__init__()
        self.token_embeddings = Embedding(vocab_size, d_model, device=device, dtype=dtype)
        self.layers = nn.ModuleList([TransformerBlock(d_model, num_heads, d_ff, max_seq_len=context_length, theta=rope_theta, device=device, dtype=dtype) for _ in range(num_layers)])
        self.ln_final = RMSNorm(d_model, device=device, dtype=dtype)
        self.lm_head = Linear(d_model, vocab_size, device=device, dtype=dtype)
        
    def forward(self, x):
        x = self.token_embeddings(x)
        for layer in self.layers:
            x = layer(x)
        x = self.ln_final(x)
        raw_logits = self.lm_head(x)
        return raw_logits


def cross_entropy(inputs, targets):
    # Cross-entropy suffices for training, but when we evaluate the model, we also want to report perplexity.  perplexity = exp( 1/𝑚 i∑𝑚=ℓ𝑖). 
    vocab_size = inputs.shape[-1]
    inputs = inputs.reshape(-1, vocab_size)
    targets = targets.reshape(-1)
    shifted = inputs - inputs.max(dim=-1, keepdim=True).values  #-> (B, V)
    #logsumexp(x)i ​= logj∑​exp(xij​)    buitin func is torch.logsumexp(inputs, dim=-1) does the shifted internally
    logsumexp_row = torch.log(torch.sum(torch.exp(shifted), dim=-1)).unsqueeze(1)  #-> (B,) and with unsqueeze to (B, 1)
    log_probs = shifted - logsumexp_row #-> (B, V)
    rows = torch.arange(inputs.shape[0], device=log_probs.device)
    selected = log_probs[rows, targets]  #->(B,) or you can do log_probs.gather(1, target.unsqueeze(1)).squeeze(1)
    loss = -selected.mean()  #mean over the batches
    return loss


def gradient_clipping(parameters, max_l2_norm):
    eps = 1e-6
    grads = [p.grad for p in parameters if p.grad is not None]
    if not grads: return
    total_norm = 0    # total_norm = sqrt(Σ_g Σ g.element²)
    for g in grads:
        total_norm += torch.sum(g.detach().float() ** 2)
    total_norm = torch.sqrt(total_norm)
    # clamping at 1.0 makes the coefficient behave as min(1.0, max_l2_norm / total_norm): only shrink when needed, otherwise multiply by 1.
    coeff = torch.clamp(max_l2_norm / (total_norm + eps), max=1.0)
    with torch.no_grad():
        for g in grads: g.mul_(coeff)    #mul_ scales every g in place with same clipping coeff (in-place so p.grad is updated)


def save_checkpoint(model, optimizer, iteration, out):
    checkpoint = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "iteration": iteration,
    }
    torch.save(checkpoint, out)


def load_checkpoint(src, model, optimizer):
    checkpoint = torch.load(src)
    model.load_state_dict(checkpoint["model"])
    optimizer.load_state_dict(checkpoint["optimizer"])
    return checkpoint["iteration"]