from models.dino import load_dino_model
import torch
import torch.nn as nn


class DinoVitEncoder(nn.Module):
    def __init__(self, model_name='dino_vits16', num_cls_tokens=1, num_reg_tokens=4):
        super(DinoVitEncoder, self).__init__()

        self.model = load_dino_model(model_name)
        self.num_cls_tokens = num_cls_tokens
        self.num_reg_tokens = num_reg_tokens
        self.dim = self.model.config.hidden_size

    def encode(self, images):
        """
        Encodes images using the DINO model.

        Args:
            images (torch.Tensor): Batch of images to encode.

        Returns:
            torch.Tensor: Encoded features from the DINO model.
        """
        # Ensure the model is in evaluation mode
        features = self.model(images).last_hidden_state  # [B, CLS+REG+IMG, D]
        # Extract the image features
        features = features[:, self.num_cls_tokens + self.num_reg_tokens:, :]

        return features

    def forward(self, images):
        return self.encode(images)

if __name__ == "__main__":
    # Example usage
    model = DinoVitEncoder()
    dummy_images = torch.randn(8, 3, 224, 224)  # Batch of 8 images
    encoded_features = model(dummy_images)
    print(encoded_features.shape)  # Should print: torch.Size([8, D])
    print(model.dim)
