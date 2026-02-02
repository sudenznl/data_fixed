import os
import torch
from torchvision import transforms
from torchvision.utils import save_image
from PIL import Image
from tkinter import Tk, filedialog
from models.unet_model import UNet

# ---------------- Ayarlar ----------------
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model_path = "models/trained/unet_fixed_edge.pt"
output_path = "outputs/predicted.png"

os.makedirs("outputs", exist_ok=True)

# ---------------- Dosya Seçimi ----------------
Tk().withdraw()  # Tk pencereyi gizle
input_path = filedialog.askopenfilename(title="Tahmin yapılacak görseli seçin",
                                        filetypes=[("Image Files", "*.png;*.jpg;*.jpeg")])

if not input_path:
    print("Hiçbir görsel seçilmedi. Çıkılıyor...")
    exit()

# ---------------- Görsel İşleme ----------------
img = Image.open(input_path).convert("RGB")
transform = transforms.Compose([
    transforms.Resize((128,128)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,0.5,0.5),(0.5,0.5,0.5))
])
img_tensor = transform(img).unsqueeze(0).to(device)

# ---------------- Model ----------------
model = UNet(in_ch=3, out_ch=3).to(device)
model.load_state_dict(torch.load(model_path, map_location=device))
model.eval()

# ---------------- Tahmin ----------------
with torch.no_grad():
    output = model(img_tensor)
    output = (output * 0.5) + 0.5
    output = torch.clamp(output, 0, 1)

save_image(output.cpu(), output_path)
print(f"Tahmin tamamlandı! Görsel kaydedildi: {output_path}")
