# 此文件用于载入DINOv3模型
import torch
from modelscope import AutoModel, AutoImageProcessor
from typing import Union, Any

# 模型名列表
Model_Names = [
    "dino_vitb16",
    "dino_vitl16",
    "dino_vits16",
    "convnext_base",
    "convnext_tiny"]

# 仓库名列表
Repo_Names = [
    "facebook/dinov3-vitb16-pretrain-lvd1689m",
    "facebook/dinov3-vitl16-pretrain-lvd1689m",
    "facebook/dinov3-vits16-pretrain-lvd1689m",
    "facebook/dinov3-convnext-base-pretrain-lvd1689m",
    "facebook/dinov3-convnext-tiny-pretrain-lvd1689m"
]


def load_dino_model(model_name: str, return_processor: bool = False) -> tuple[Any, Any] | Any:
    """
    载入DINOv3模型
    :param return_processor: 是否返回处理器
    :param model_name: 模型名
    :return: 模型
    """

    if model_name not in Model_Names:
        raise ValueError(f"Model name '{model_name}' is not supported. Choose from {Model_Names}.")

    repo_name = Repo_Names[Model_Names.index(model_name)]
    dino_model = AutoModel.from_pretrained(repo_name)

    if not dino_model:
        raise ValueError(f"Failed to load model from repository '{repo_name}'.")
    else:
        print(f"Successfully loaded model '{model_name}' from repository '{repo_name}'.")

    if return_processor:
        dino_processor = AutoImageProcessor.from_pretrained(repo_name)
        return dino_model, dino_processor

    return dino_model


if __name__ == "__main__":
    # 测试载入模型
    model, processor = load_dino_model("convnext_tiny", return_processor=True)
    print(model.config.hidden_sizes)  # 输出模型的隐藏层大小
    print(processor)
    x = torch.randn((1, 3, 224, 224))  # 模拟输入
    features = model(x, output_hidden_states=True)
    print(features.pooler_output.shape)  # 输出特征的形状
