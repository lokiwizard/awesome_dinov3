from torchvision.datasets import ImageFolder
from models.dino import load_dino_model
import torch
from tqdm import tqdm
from utils.wrap_for_classification import ClassificationWrapper

def train():

    model_name = 'dino_vits16'
    model, processor = load_dino_model(model_name, return_processor=True)


    dataset = ImageFolder(root=r'D:\pyproject\awesome_dinov3\data\clean_or_dirty\train', transform=processor)

    dataloader = torch.utils.data.DataLoader(dataset, batch_size=8, shuffle=True, num_workers=4)

    num_classes = len(dataset.classes)
    print(f"Number of classes: {num_classes}")
    model = ClassificationWrapper(model, num_classes=num_classes, model_type='vit')

    model.train()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # 计算可训练参数数量
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    # 转换为M为单位
    total_params_m = total_params / 1e6
    print(f"Total trainable parameters: {total_params_m:.4f}M")


    criterion = torch.nn.CrossEntropyLoss()

    for epoch in range(200):
        total_loss = 0.0
        print(f"Epoch {epoch + 1}/{200}")
        for images, labels in tqdm(dataloader):
            images, labels = images.pixel_values[0].to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        avg_loss = total_loss / len(dataloader)
        print(f"Average loss: {avg_loss:.4f}")

    # 保存模型
    torch.save(model.state_dict(), f'{model_name}_clean_or_dirty.pth')

if __name__ == '__main__':
    train()
