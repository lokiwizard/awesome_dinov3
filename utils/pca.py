# 此工具用于进行PCA降维和可视化
from PIL import Image
from sklearn.decomposition import PCA
import math
import numpy as np
import torch
from typing import List, Sequence, Union, Optional
import torch.nn.functional as F


def load_image(image_path):
    """加载图像并转换为RGB格式"""
    image = Image.open(image_path)
    return image.convert('RGB')


def pca_vis_for_vit(
    tokens,
    image_size=224,
    patch_size=16,
    num_register_tokens=0,
    exclude_cls=True,
    return_pil=True,
    upscale=True,
    per_channel_normalize=True,
):
    try:
        if isinstance(tokens, torch.Tensor):
            tokens = tokens.detach().cpu().numpy()
    except Exception as e:
        print(f"Error converting tokens to numpy array: {e}")
        pass

    tokens = np.asarray(tokens)
    if tokens.ndim == 3:
        # (B, S, D) -> (S, D)，取第一张
        tokens = tokens[0]
    assert tokens.ndim == 2, f"tokens must be (seq_len, dim), got {tokens.shape}"
    seq_len, dim = tokens.shape

    drop = (1 if exclude_cls else 0) + int(num_register_tokens)

    exp_patches = (image_size // patch_size) ** 2
    if seq_len - drop == exp_patches:
        num_patches = exp_patches
        h = w = image_size // patch_size
    else:
        # 从实际剩余 token 推断
        num_patches = seq_len - drop
        root = int(round(math.sqrt(num_patches)))
        if root * root != num_patches:
            raise ValueError(
                f"无法将 {num_patches} 个 patch token 重排为正方网格；"
            )
        h = w = root

    patch_feats = tokens[drop:drop + num_patches]  # (N, D)
    pca = PCA(n_components=3, svd_solver="auto", random_state=0)
    proj = pca.fit_transform(patch_feats)  # (N, 3)

    if per_channel_normalize:
        for c in range(3):
            v = proj[:, c]
            v = (v - v.min()) / (v.max() - v.min() + 1e-8)
            proj[:, c] = v
    else:
        v = proj
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
        proj = v

    proj = (proj * 255.0).clip(0, 255).astype(np.uint8)  # (N, 3)

    # ---- 重排为 (H, W, 3) ----
    rgb_small = proj.reshape(h, w, 3)  # patch 网格

    # ---- 上采样回原图尺寸 ----
    if upscale:
        im = Image.fromarray(rgb_small, mode="RGB").resize(
            (image_size, image_size), resample=Image.BILINEAR
        )
    else:
        im = Image.fromarray(rgb_small, mode="RGB")

    return im if return_pil else np.array(im, dtype=np.uint8)


def pca_vis_for_cnn(
    feats: Union["torch.Tensor", Sequence["torch.Tensor"]],
    target_size: Optional[tuple] = None,
    use_all_scales: bool = True,
    per_channel_standardize: bool = True,
    per_channel_l2norm: bool = False,
    unify_to_max_res: bool = True,
    return_pil: bool = True,
    upsample_mode: str = "bilinear",
    seed: int = 0,
):
    if isinstance(feats, torch.Tensor):
        feats_list: List[torch.Tensor] = [feats]
    else:
        feats_list: List[torch.Tensor] = list(feats)
        assert len(feats_list) > 0, "feats 为空列表"

    # 只取 batch=0
    feats_list = [x[:1] for x in feats_list]  # (1,C,H,W)

    # 是否只用一个尺度
    if not use_all_scales and len(feats_list) > 1:
        feats_list = [feats_list[-1]]  # 通常最后一层

    # 目标空间尺寸
    if target_size is None:
        if unify_to_max_res:
            H = max(x.shape[2] for x in feats_list)
            W = max(x.shape[3] for x in feats_list)
            target_size = (H, W)
        else:
            target_size = feats_list[0].shape[2], feats_list[0].shape[3]

    # 上采样到同一分辨率，并按需做标准化/归一化
    ups: List[torch.Tensor] = []
    for fmap in feats_list:
        # -> (1,C,Ht,Wt)
        if (fmap.shape[2], fmap.shape[3]) != target_size:
            fmap = F.interpolate(fmap, size=target_size, mode=upsample_mode, align_corners=False if upsample_mode=="bilinear" else None)

        # (1,C,H,W) -> (C,H,W)
        fmap = fmap[0]

        if per_channel_standardize:
            # z-score：对每个通道独立标准化
            c = fmap.shape[0]
            fmap = fmap.view(c, -1)
            mean = fmap.mean(dim=1, keepdim=True)
            std = fmap.std(dim=1, keepdim=True) + 1e-6
            fmap = (fmap - mean) / std
            fmap = fmap.view(c, *target_size)

        if per_channel_l2norm:
            # 对每个通道做 L2 归一化（像素维度）
            c = fmap.shape[0]
            fmap = fmap.view(c, -1)
            fmap = fmap / (torch.norm(fmap, dim=1, keepdim=True) + 1e-6)
            fmap = fmap.view(c, *target_size)

        ups.append(fmap)

    # 按通道拼接各尺度： (C_total, H, W)
    feat_cat = torch.cat(ups, dim=0)  # (C_total, H, W)

    # 每个像素 = 一个向量： (H*W, C_total)
    Ht, Wt = target_size
    feat_vec = feat_cat.permute(1, 2, 0).contiguous().view(-1, feat_cat.shape[0])  # (Npix, C_total)

    # PCA -> 3D
    pca = PCA(n_components=3, svd_solver="auto", random_state=seed)
    proj = pca.fit_transform(feat_vec.detach().cpu().numpy())  # (Npix, 3)

    # 归一化到 [0,255]（整体 min-max 或分通道都可；这里做分通道更稳）
    for k in range(3):
        v = proj[:, k]
        v = (v - v.min()) / (v.max() - v.min() + 1e-8)
        proj[:, k] = v
    rgb = (proj * 255.0).clip(0, 255).astype(np.uint8).reshape(Ht, Wt, 3)

    img = Image.fromarray(rgb, mode="RGB")
    return img if return_pil else rgb


