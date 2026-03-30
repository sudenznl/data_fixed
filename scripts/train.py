import os
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, random_split
from models.unet_model import UNet
from scripts.utils import FixedDataset, get_augmented_transform
from torchvision.utils import save_image
import matplotlib.pyplot as plt

# ---------------- Ayarlar ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
data_root = os.path.join("data", "data_fixed")

batch_size = 4
epochs = 25
img_size = 128
lr = 1e-4

save_model_path = "models/trained/unet_fixed_edge.pt"
output_dir = "outputs/sample_outputs"
plot_path = "outputs/loss_plot.png"

os.makedirs("models/trained", exist_ok=True)
os.makedirs(output_dir, exist_ok=True)
os.makedirs("outputs", exist_ok=True)

# ---------------- Edge Loss ----------------
def edge_loss(pred, target):
    # RGB → Grayscale
    pred_gray = 0.299 * pred[:,0:1,:,:] + 0.587 * pred[:,1:2,:,:] + 0.114 * pred[:,2:3,:,:]
    target_gray = 0.299 * target[:,0:1,:,:] + 0.587 * target[:,1:2,:,:] + 0.114 * target[:,2:3,:,:]

    sobel_x = torch.tensor([[1,0,-1],[2,0,-2],[1,0,-1]],
                           dtype=torch.float32, device=pred.device).view(1,1,3,3)
    sobel_y = sobel_x.transpose(2,3)

    pred_edge_x = F.conv2d(pred_gray, sobel_x, padding=1)
    pred_edge_y = F.conv2d(pred_gray, sobel_y, padding=1)
    target_edge_x = F.conv2d(target_gray, sobel_x, padding=1)
    target_edge_y = F.conv2d(target_gray, sobel_y, padding=1)

    pred_edges = torch.sqrt(pred_edge_x**2 + pred_edge_y**2 + 1e-6)
    target_edges = torch.sqrt(target_edge_x**2 + target_edge_y**2 + 1e-6)

    return F.l1_loss(pred_edges, target_edges)

# ---------------- Dataset ----------------
transform = get_augmented_transform(img_size)
full_dataset = FixedDataset(data_root, transform)

# Train / Validation Split
train_size = int(0.8 * len(full_dataset))
val_size = len(full_dataset) - train_size
train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size]) #model için kafasına göre dataset'ten alıyor.

train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

# ---------------- Model ----------------
model = UNet(in_ch=3, out_ch=3).to(device)
l1_loss = nn.L1Loss()
optimizer = torch.optim.Adam(model.parameters(), lr=lr)

train_losses = []
val_losses = []

# ---------------- Eğitim ----------------
for epoch in range(epochs):
    # -------- TRAIN --------
    model.train()
    train_loss = 0

    for inputs, targets in train_loader:
        inputs, targets = inputs.to(device), targets.to(device)

        optimizer.zero_grad()
        outputs = model(inputs)

        loss = l1_loss(outputs, targets) + 1.0 * edge_loss(outputs, targets)
        loss.backward()
        optimizer.step()

        train_loss += loss.item()

    train_loss /= len(train_loader)
    train_losses.append(train_loss)

    # -------- VALIDATION --------
    model.eval()
    val_loss = 0
    with torch.no_grad():
        for inputs, targets in val_loader:
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = l1_loss(outputs, targets) + 0.7 * edge_loss(outputs, targets)
            val_loss += loss.item()

    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    print(f"Epoch [{epoch+1}/{epochs}] | Train: {train_loss:.4f} | Val: {val_loss:.4f}")

    # -------- Görsel kayıt --------
    if (epoch + 1) % 3 == 0:
        # Val datasından örnek al
        sample_input, _ = val_dataset[0]
        with torch.no_grad():
            output = model(sample_input.unsqueeze(0).to(device))
            output = (output * 0.5) + 0.5
            output = torch.clamp(output, 0, 1)
        save_image(output.cpu(), os.path.join(output_dir, f"epoch_{epoch+1}.png"))

# ---------------- Loss Grafiği ----------------
plt.figure()
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Validation Loss")
plt.xlabel("Epoch")
plt.ylabel("Loss")
plt.legend()
plt.title("Overfitting Analizi")
plt.savefig(plot_path)
plt.show()

# ---------------- Model Kaydet ----------------
torch.save(model.state_dict(), save_model_path)
print(f"Model kaydedildi: {save_model_path}")
print(f"Loss grafiği kaydedildi: {plot_path}")
