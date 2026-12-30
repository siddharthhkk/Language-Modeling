import torch.nn as nn
import torch
import math

def lr_cosine_schedule(it, max_learning_rate, min_learning_rate, warmup_iters, cosine_cycle_iters):
    if it < warmup_iters:  # Warm-up
        lr = (it / warmup_iters) * max_learning_rate

    elif it <= cosine_cycle_iters and it >= warmup_iters:  # Cosine annealing
        progress = ((it - warmup_iters) / (cosine_cycle_iters - warmup_iters))
        lr = min_learning_rate + (1/2) * (1 + math.cos(progress * math.pi)) * (max_learning_rate - min_learning_rate)

    else:   # Post-annealing it > cosine_cycle_iters
        lr = min_learning_rate
    return lr


class SGD(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3):
        if lr < 0:
            raise ValueError(f"Invalid learning rate: {lr}")
        defaults = {"lr" : lr}
        super().__init__(params, defaults)
    
    def step(self, closure):
        loss = None if closure is None else closure()
        for grp in self.param_groups:
            lr = grp['lr']
            for p in grp['params']:
                if p.grad is None: continue

                state = self.state[p]    # Get state associated with p 
                t = state.get("t", 0)    # Get iteration number from the state, or 0.
                grad = p.grad.data
                p.data -= lr / math.sqrt(t + 1) * grad    #𝜃𝑡+1 = 𝜃𝑡 − 𝛼*√𝑡+1 ∇𝐿(𝜃𝑡; 𝐵𝑡) 
                state["t"] = t + 1
        return loss


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = {"lr" : lr, "betas" : betas, "eps" : eps, "weight_decay" : weight_decay}
        super().__init__(params, defaults)

    def step(self, closure=None):
        with torch.no_grad():
            for grp in self.param_groups:
                lr = grp["lr"]
                betas = grp["betas"]
                eps = grp["eps"]
                weight_decay = grp["weight_decay"]
                for p in grp["params"]:
                    if p.grad is None: continue

                    state = self.state[p]
                    t = state.get("t", 0) + 1 #creates a new "t" in state
                    state["t"] = t
                    if "m" not in state:
                        state["m"] = torch.zeros_like(p)
                        state["v"] = torch.zeros_like(p)
                    state["m"] = (betas[0] * state["m"] + (1 - betas[0]) * p.grad)    # m ← β1 m + (1−β1) g
                    state["v"] = (betas[1] * state["v"] + (1 - betas[1]) * p.grad**2)    # v ← β2 v + (1−β2) g²
                    bc1 = 1 - betas[0]**t
                    bc2 = 1 - betas[1]**t
                    denom = state["v"].sqrt() / math.sqrt(bc2) + eps  # not doing math.sqrt(state["v"]) as that will overwrite our second moment
                    # p_new = (1 - lr * lambda) * p_old - (lr / bc1) * m / (sqrt(v / bc2) + eps)
                    p.mul_(1 - lr * weight_decay)      
                    p.addcdiv_(state["m"], denom, value=-(lr / bc1))
                    