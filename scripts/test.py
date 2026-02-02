import os
import torch
from PIL import Image
from torchvision.utils import save_image
from scripts.utils import get_test_transform
from models.unet_model import UNet

# ---------------- Ayarlar ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "models/trained/unet_fixed_cpu.pt"
input_path = "data/data_fixed/tasarim_1/input/drawing.png"
output_dir = "outputs/sample_outputs"
output_file = "test_output.png"
img_size = 128
os.makedirs(output_dir, exist_ok=True)

# ---------------- Transform ----------------
transform = get_test_transform(img_size)

# ---------------- Model ----------------
model = UNet(in_ch=3, out_ch=3).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ---------------- Tahmin ----------------
input_img = Image.open(input_path).convert("RGB")
input_tensor = transform(input_img).unsqueeze(0).to(device)

with torch.no_grad():
    output = model(input_tensor)
    output = (output * 0.5) + 0.5

# Çıktıyı kaydet
save_image(output.cpu(), os.path.join(output_dir, output_file))
print(f"Çıktı kaydedildi: {os.path.join(output_dir, output_file)}")

