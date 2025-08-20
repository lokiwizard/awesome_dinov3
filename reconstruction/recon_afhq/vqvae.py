from encoder import DinoVitEncoder
from decoder import DinoVitDecoder
from models.vq import VectorQuantizer
import torch
import torch.nn as nn
import math


class DinoVitVQVAE(nn.Module):
    def __init__(self, num_embeddings=4096,
                 embedding_dim=512,
                 commitment_cost=0.25,
                 patch_size=16,
                 model_name='dino_vits16',
                 num_cls_tokens=1,
                 num_reg_tokens=4):

        super(DinoVitVQVAE, self).__init__()

        self.encoder = DinoVitEncoder(model_name=model_name,
                                      num_cls_tokens=num_cls_tokens,
                                      num_reg_tokens=num_reg_tokens)

        self.quantizer = VectorQuantizer(num_embeddings, embedding_dim, commitment_cost)

        upsample_nums = math.sqrt(patch_size)
        self.decoder = DinoVitDecoder(
            in_channels=embedding_dim,
            out_channels=3,
            base_channels=256,
            num_upsamples=int(upsample_nums),
            heads=8,
            attn_stages=2,
            se=False
        )

        # projector for the encoder output
        self.encoder_dim = self.encoder.dim
        self.proj = nn.Linear(self.encoder_dim, embedding_dim)

    def encode(self, images):
        """
        Encodes images using the DINO model and projects to the quantizer dimension.

        Args:
            images (torch.Tensor): Batch of images to encode.

        Returns:
            torch.Tensor: Encoded features projected to the quantizer dimension.
        """
        features = self.encoder(images)  # [B, N, D]
        return self.proj(features)  # [B, N, embedding_dim]

    def decode(self, quantized):
        """
        Decodes quantized features back to image space.

        Args:
            quantized (torch.Tensor): Quantized features from the vector quantizer.

        Returns:
            torch.Tensor: Reconstructed images.
        """
        return self.decoder(quantized)

    def forward(self, images):
        """
        Forward pass through the VQVAE model.

        Args:
            images (torch.Tensor): Batch of images to encode and decode.

        Returns:
            tuple: (reconstructed images, quantized features, vq_loss, perplexity)
        """
        z = self.encode(images)  # [B, N, embedding_dim]
        z_q, vq_loss, _, perplexity = self.quantizer(z)  # [B, C, P, P]
        reconstructed = self.decode(z_q)  # [B, C, H, W]
        return reconstructed, z_q, vq_loss, perplexity

if __name__ == "__main__":
    B, C, H, W = 2, 3, 256, 256           # 输入 [B,3,256,256]
    model = DinoVitVQVAE(
        num_embeddings=4096,
        embedding_dim=512,
        commitment_cost=0.25,
        patch_size=16,
        model_name='dino_vits16',
        num_cls_tokens=1,
        num_reg_tokens=4
    )
    x = torch.randn(B, C, H, W)
    recon, z_q, vq_loss, perplexity = model(x)
    print(recon.shape)      # [B,3,256,256]
    print(z_q.shape)       # [B,512,16,16]
    print(vq_loss.item())   # scalar
    print(perplexity.item())# scalar




