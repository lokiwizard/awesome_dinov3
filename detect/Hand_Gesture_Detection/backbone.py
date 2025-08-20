from models.dino import load_dino_model
import torch
import torch.nn as nn


class DinoBackbone(nn.Module):

    def __init__(self, model_name='convnext_base', freeze=True):
        super(DinoBackbone, self).__init__()
        self.model = load_dino_model(model_name)
        if freeze:
            for param in self.model.parameters():
                param.requires_grad = False

    def forward(self, x):
        # get three scales of features
        features = self.model(x, output_hidden_states=True)

        P3 = features.hidden_states[2]  # 1/8
        P4 = features.hidden_states[3]  # 1/16
        P5 = features.hidden_states[4]  # 1/32

        return [P3, P4, P5]


if __name__ == "__main__":
    # 测试DinoBackbone
    model = DinoBackbone(model_name='convnext_base', freeze=True)
    x = torch.randn((1, 3, 224, 224))  # 模拟输入
    x = model(x)
    for i, feature in enumerate(x):
        print(f"Feature P{i+3} shape: {feature.shape}")  # 输出特征的形状








