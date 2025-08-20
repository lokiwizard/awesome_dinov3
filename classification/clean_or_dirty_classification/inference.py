from models.dino import load_dino_model
import torch
from tqdm import tqdm
from utils.wrap_for_classification import ClassificationWrapper
from torchvision.datasets import ImageFolder
import os
from PIL import Image
import pandas as pd


def inference(model_path, image_path):
    model_name = 'dino_vits16'
    model, processor = load_dino_model(model_name, return_processor=True)

    # 包装模型
    model = ClassificationWrapper(model, num_classes=2, model_type='vit')

    # 加载模型权重
    model.load_state_dict(torch.load(model_path, map_location='cpu'))
    model = model.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))

    dataset = ImageFolder(root=r'D:\pyproject\awesome_dinov3\data\clean_or_dirty\train', transform=processor)
    id2class = {i: cls for i, cls in enumerate(dataset.classes)}
    print(f"ID to class mapping: {id2class}")

    # 加载图片
    image_list = os.listdir(image_path)
    images = [os.path.join(image_path, img) for img in image_list if img.endswith(('jpg', 'png', 'jpeg'))]

    res = []

    for img_path in tqdm(images):
        image = Image.open(img_path).convert('RGB')
        image = processor(image, return_tensors='pt').pixel_values[0].unsqueeze(0)
        image = image.to(torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
        model.eval()
        with torch.no_grad():
            outputs = model(image)
            _, predicted = torch.max(outputs, 1)
            predicted_class = id2class[predicted.item()]
            print(f"Image: {img_path}, Predicted class: {predicted_class}")
            res.append(predicted_class)
    return res



if __name__ == '__main__':
    res = inference(
        model_path=r'D:\pyproject\awesome_dinov3\classification\clean_or_dirty_classification\dino_vits16_clean_or_dirty.pth',
        image_path=r'D:\pyproject\awesome_dinov3\data\clean_or_dirty\test'
    )
    submission = pd.read_csv(
        r'D:\pyproject\awesome_dinov3\data\clean_or_dirty\sample_submission.csv'
    )
    submission['label'] = res
    submission.to_csv(r'D:\pyproject\awesome_dinov3\data\clean_or_dirty\submission.csv', index=False)
    print("Submission saved successfully.")
