import os
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

class FixedDataset(Dataset):
    def __init__(self, root_dir, transform=None):
        self.pairs = []
        self.transform = transform

        for tasarim in os.listdir(root_dir):
            tasarim_path = os.path.join(root_dir, tasarim)
            input_dir = os.path.join(tasarim_path, "input")
            target_dir = os.path.join(tasarim_path, "target")

            target_file = os.listdir(target_dir)[0]
            target_path = os.path.join(target_dir, target_file)

            for input_file in os.listdir(input_dir):
                input_path = os.path.join(input_dir, input_file)
                self.pairs.append((input_path, target_path))

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        input_path, target_path = self.pairs[idx]
        input_img = Image.open(input_path).convert("RGB")
        target_img = Image.open(target_path).convert("RGB")

        if self.transform:
            input_img = self.transform(input_img)
            target_img = self.transform(target_img)

        return input_img, target_img

# CPU dostu augment ve normalize
def get_augmented_transform(img_size=128):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=10),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])

def get_test_transform(img_size=128):
    return transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.5]*3, [0.5]*3)
    ])
