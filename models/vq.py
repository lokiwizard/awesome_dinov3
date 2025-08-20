import torch
import torch.nn as nn
import torch.nn.functional as F

# -----------------------------
# Standard Vector Quantizer
# -----------------------------
class VectorQuantizer(nn.Module):
    """
    VQ-VAE vector quantization (standard).
    Args:
        num_codes: codebook size K
        code_dim: embedding dim D
        beta: commitment cost
    Input:
        z: [B, C, H, W]  (channels-first, C=D)
    Output:
        z_q: quantized tensor, same shape as z
        vq_loss: scalar loss = codebook_loss + beta * commitment_loss
        codes: [B, H, W] chosen code indices
        perplexity: scalar, code usage metric
    """
    def __init__(self, num_codes: int, code_dim: int, beta: float = 0.25):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.beta = beta

        self.codebook = nn.Embedding(num_codes, code_dim)
        self.codebook.weight.data.uniform_(-1.0 / num_codes, 1.0 / num_codes)

    def forward(self, z: torch.Tensor):

        if z.dim() == 3:
            # [B, N, D] -> [B, D, H, W]
            B, N, C = z.shape
            H = W = int(N ** 0.5)
            z = z.permute(0, 2, 1).reshape(B, C, H, W)  # [B, C, H, W]

        B, C, H, W = z.shape
        z_flat = z.permute(0, 2, 3, 1).reshape(-1, C)           # [BHW, C]

        # distances: ||z - e||^2 = ||z||^2 + ||e||^2 - 2 z·e
        e = self.codebook.weight                                  # [K, C]
        z2 = (z_flat ** 2).sum(1, keepdim=True)                   # [BHW, 1]
        e2 = (e ** 2).sum(1)                                      # [K]
        ze = z_flat @ e.t()                                       # [BHW, K]
        d = z2 + e2 - 2 * ze                                      # [BHW, K]

        codes = torch.argmin(d, dim=1)                            # [BHW]
        z_q_flat = F.embedding(codes, e)                          # [BHW, C]
        z_q = z_q_flat.view(B, H, W, C).permute(0, 3, 1, 2)       # [B, C, H, W]

        # losses
        # stop-grad on z_q for commitment; on z for codebook loss
        commit_loss = F.mse_loss(z.detach(), z_q)
        codebook_loss = F.mse_loss(z, z_q.detach())
        vq_loss = codebook_loss + self.beta * commit_loss

        # straight-through estimator
        z_q = z + (z_q - z).detach()

        # perplexity
        with torch.no_grad():
            one_hot = F.one_hot(codes, self.num_codes).float()    # [BHW, K]
            avg_probs = one_hot.mean(0) + 1e-10
            perplexity = torch.exp(- (avg_probs * avg_probs.log()).sum())

        codes = codes.view(B, H, W)
        return z_q, vq_loss, codes, perplexity

# -----------------------------
# EMA Vector Quantizer (codebook updated by EMA)
# -----------------------------
class VectorQuantizerEMA(nn.Module):
    """
    VQ-VAE with EMA codebook updates (no explicit codebook_loss).
    Args:
        num_codes: K
        code_dim: D
        beta: commitment cost
        decay: EMA decay (e.g., 0.99 or 0.999)
        eps: small constant to avoid divide-by-zero
    """
    def __init__(self, num_codes: int, code_dim: int, beta: float = 0.25,
                 decay: float = 0.99, eps: float = 1e-5):
        super().__init__()
        self.num_codes = num_codes
        self.code_dim = code_dim
        self.beta = beta
        self.decay = decay
        self.eps = eps

        embed = torch.randn(num_codes, code_dim)
        embed = F.normalize(embed, dim=1)
        self.register_buffer('embed', embed)                      # codebook weights
        self.register_buffer('ema_count', torch.zeros(num_codes))
        self.register_buffer('ema_mean', torch.zeros(num_codes, code_dim))

    @torch.no_grad()
    def _ema_update(self, z_flat, codes):
        one_hot = F.one_hot(codes, self.num_codes).type_as(z_flat)       # [N, K]
        count = one_hot.sum(0)                                           # [K]
        mean = one_hot.t() @ z_flat                                      # [K, D]

        self.ema_count.mul_(self.decay).add_(count, alpha=1 - self.decay)
        self.ema_mean.mul_(self.decay).add_(mean,  alpha=1 - self.decay)

        n = self.ema_count.sum()
        # Laplace smoothing of counts
        smoothed_count = (self.ema_count + self.eps) / (n + self.num_codes * self.eps)
        self.embed.copy_(self.ema_mean / smoothed_count.unsqueeze(1))

    def forward(self, z: torch.Tensor):
        if z.dim() == 3:
            # [B, N, D] -> [B, D, H, W]
            B, N, C = z.shape
            H = W = int(N ** 0.5)
            z = z.permute(0, 2, 1).reshape(B, C, H, W)  # [B, C, H, W]
        B, C, H, W = z.shape
        z_flat = z.permute(0, 2, 3, 1).reshape(-1, C)                 # [BHW, C]

        # nearest codes by L2
        z2 = (z_flat ** 2).sum(1, keepdim=True)                        # [N,1]
        e2 = (self.embed ** 2).sum(1)                                  # [K]
        ze = z_flat @ self.embed.t()                                   # [N,K]
        d = z2 + e2 - 2 * ze
        codes = torch.argmin(d, dim=1)                                 # [N]

        # quantize
        z_q_flat = F.embedding(codes, self.embed)                      # [N, C]
        z_q = z_q_flat.view(B, H, W, C).permute(0, 3, 1, 2)            # [B, C, H, W]

        # commitment loss (no codebook_loss term in EMA variant)
        vq_loss = self.beta * F.mse_loss(z.detach(), z_q)

        # STE
        z_q = z + (z_q - z).detach()

        # EMA update (no grad)
        self._ema_update(z_flat.detach(), codes.detach())

        # perplexity
        with torch.no_grad():
            one_hot = F.one_hot(codes, self.num_codes).float()
            avg_probs = one_hot.mean(0) + 1e-10
            perplexity = torch.exp(- (avg_probs * avg_probs.log()).sum())

        codes = codes.view(B, H, W)
        return z_q, vq_loss, codes, perplexity

if __name__ == "__main__":
    B, C, H, W = 4, 256, 16, 16  # 假设编码器输出 [B, D, H_p, W_p]
    x = torch.randn(B, C, H, W)

    vq = VectorQuantizer(num_codes=1024, code_dim=C, beta=0.25)
    z_q, vq_loss, codes, ppl = vq(x)


    vq_ema = VectorQuantizerEMA(num_codes=1024, code_dim=C, beta=0.25, decay=0.99)
    z_q2, vq_loss2, codes2, ppl2 = vq_ema(x)