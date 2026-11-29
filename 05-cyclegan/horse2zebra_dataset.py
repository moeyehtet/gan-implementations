import os
import glob
import torch
import torchvision.transforms as transforms
from PIL import Image
from torch.utils.data import Dataset

class Horse2ZebraDataset(Dataset):
    def __init__(self, root, split="train", crop_size=256):
        self.root = root
        horse_dir = split + 'A'
        zebra_dir = split + 'B'
        self.horse_paths = sorted(glob.glob(os.path.join(root, horse_dir, "*.jpg")))
        self.zebra_paths = sorted(glob.glob(os.path.join(root, zebra_dir, "*.jpg")))
        self.train = (split == "train")
        
        self.augment = transforms.Compose([
            transforms.Resize((crop_size, crop_size), antialias=True),
            transforms.RandomCrop(crop_size),
            transforms.RandomHorizontalFlip(),
        ])
        self.to_tensor = transforms.ToTensor()
        self.normalize = transforms.Normalize(mean=[0.5] * 3, std=[0.5] * 3)

    def __len__(self):
        return len(self.horse_paths)

    def __getitem__(self, idx):
        # get a horse image
        horse_img = Image.open(self.horse_paths[idx]).convert("RGB")

        # get a zebra image (random)
        random_idx = torch.randint(0, len(self.zebra_paths), (1,)).item()
        zebra_img = Image.open(self.zebra_paths[random_idx]).convert("RGB")

        # convert to tensor
        horse_img = self.to_tensor(horse_img)
        zebra_img = self.to_tensor(zebra_img)
    
        # augment if training
        if self.train:
            horse_img = self.augment(horse_img)
            zebra_img = self.augment(zebra_img)

        # normalize
        horse_img = self.normalize(horse_img)
        zebra_img = self.normalize(zebra_img)

        return horse_img, zebra_img

