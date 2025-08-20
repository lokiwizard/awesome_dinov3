from data.afhq.afhq import get_afhq_data_loader
from reconstruction.recon_afhq.vqvae import DinoVitVQVAE
import torch
from tqdm import tqdm
import matplotlib.pyplot as plt



def train():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load the data
    train_loader, val_loader, num_classes = get_afhq_data_loader(
        root_dir=r"D:\pyproject\awesome_dinov3\data\afhq",
        batch_size=16,
        test_size=0.2,
        random_state=42,
        use_data_augmentation=True,
        image_size=224,
        num_workers=4
    )

    # Initialize the model
    model = DinoVitVQVAE().to(device)

    # freeze the encoder
    for param in model.encoder.parameters():
        param.requires_grad = False

    # print trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Number of trainable parameters: {trainable_params}")

    # Define the optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    # Training loop
    num_epochs = 50

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for batch in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{num_epochs}"):
            images, _ = batch
            images = images.to(device)

            optimizer.zero_grad()
            recon, vq, vq_loss, perplexity = model(images)
            recon_loss = torch.nn.functional.mse_loss(recon, images)
            loss = recon_loss + vq_loss

            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        avg_loss = running_loss / len(train_loader)
        print(f"Epoch [{epoch + 1}/{num_epochs}], Loss: {avg_loss:.4f}, "
              f"VQ Loss: {vq_loss.item():.4f}, "
              f"Reconstruction Loss: {recon_loss.item():.4f}, "
              f"Perplexity: {perplexity.item():.4f}")

        # Validation step, visualize the origin image and reconstructed image
        model.eval()
        with torch.no_grad():
            val_loss = 0.0
            for val_batch in tqdm(val_loader, desc="Validation"):
                val_images, _ = val_batch
                val_images = val_images.to(device)

                recon, vq, vq_loss, perplexity = model(val_images)
                recon_loss = torch.nn.functional.mse_loss(recon, val_images)
                loss = recon_loss + vq_loss

                val_loss += loss.item()
            avg_val_loss = val_loss / len(val_loader)
            print(f"Validation Loss: {avg_val_loss:.4f}")
            # Visualize the first batch of images and their reconstructions
            val_images = val_images.cpu()
            recon_images = recon.cpu()
            # unnormalize images
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            val_images = (val_images * std + mean).clamp(0, 1)
            recon_images = (recon_images * std + mean).clamp(0, 1)

            fig, axes = plt.subplots(2, 8, figsize=(16, 4))
            for i in range(8):
                axes[0, i].imshow(val_images[i].permute(1, 2, 0).numpy())
                axes[0, i].axis('off')
                axes[1, i].imshow(recon_images[i].permute(1, 2, 0).numpy())
                axes[1, i].axis('off')
            plt.suptitle(f"Epoch {epoch + 1} - Original vs Reconstructed")
            plt.show()


if __name__ == "__main__":
    train()
