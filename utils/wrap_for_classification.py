import torch
import torch.nn as nn


class ClassificationWrapper(nn.Module):
    """
    A wrapper for a model to adapt it for classification tasks.
    It adds a linear layer on top of the model's output.
    """

    def __init__(self, model, num_classes: int, model_type: str = 'vit', freeze_backbone: bool = True):
        super(ClassificationWrapper, self).__init__()
        self.model = model

        if model_type not in ['vit', 'convnext']:
            raise ValueError("model_type must be either 'vit' or 'convnext'.")
        if model_type == 'vit':
            self.classifier = nn.Linear(model.config.hidden_size, num_classes)
        elif model_type == 'convnext':
            self.classifier = nn.Linear(model.config.hidden_sizes[-1], num_classes)

        if freeze_backbone:
            for param in self.model.parameters():
                param.requires_grad = False
            for param in self.classifier.parameters():
                param.requires_grad = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.model(x)
        logits = self.classifier(features.pooler_output)
        return logits