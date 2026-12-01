import os
import sys
import time
import argparse
import yaml
from tqdm import tqdm
import itertools
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from model import Generator, Discriminator
from horse2zebra_dataset import Horse2ZebraDataset
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from utils.weights_init import weights_init_normal
from utils.visualization import save_cyclegan_images

class ImageBuffer:
    def __init__(self, max_size=50):
        self.max_size = max_size
        self.images = []

    def query(self, imgs):
        out = []

        for img in imgs.detach():
            img = img.unsqueeze(0)
            if len(self.images) < self.max_size:
                self.images.append(img)
                out.append(img)
            elif random.random() < 0.5:
                idx = random.randrange(self.max_size)
                out.append(self.images[idx].clone())
                self.images[idx] = img
            else:
                out.append(img)

        return torch.cat(out, dim=0)

def train_step(G_AB, G_BA, D_A, D_B, real_A, real_B, opt_G, opt_D, buffer_A, buffer_B, lambda_cycle):
    criterion_gan = nn.MSELoss()
    criterion_cycle = nn.L1Loss()
    
    # generator update
    opt_G.zero_grad()

    fake_B = G_AB(real_A)
    fake_A = G_BA(real_B)
    
    pred_fake_B = D_B(fake_B)
    pred_fake_A = D_A(fake_A)

    loss_gan = criterion_gan(pred_fake_B, torch.ones_like(pred_fake_B)) + criterion_gan(pred_fake_A, torch.ones_like(pred_fake_A))

    loss_cycle = criterion_cycle(G_BA(fake_B), real_A) + criterion_cycle(G_AB(fake_A), real_B)

    # TODO: implement optional identity loss

    g_loss = loss_gan + lambda_cycle * loss_cycle

    g_loss.backward()
    opt_G.step()

    # discriminator update
    opt_D.zero_grad()

    pred_real_A = D_A(real_A)
    pred_fake_A = D_A(buffer_A.query(fake_A))

    loss_D_A = 0.5 * (criterion_gan(pred_real_A, torch.ones_like(pred_real_A)) + criterion_gan(pred_fake_A, torch.zeros_like(pred_fake_A)))

    pred_real_B = D_B(real_B)
    pred_fake_B = D_B(buffer_B.query(fake_B))

    loss_D_B = 0.5 * (criterion_gan(pred_real_B, torch.ones_like(pred_real_B)) + criterion_gan(pred_fake_B, torch.zeros_like(pred_fake_B)))

    d_loss = loss_D_A + loss_D_B

    d_loss.backward()
    opt_D.step()
    
    return {
        "g_loss": g_loss.item(),
        "loss_gan": loss_gan.item(),
        "loss_cycle": loss_cycle.item(),
        "loss_D_A": loss_D_A.item(),
        "loss_D_B": loss_D_B.item(),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="config.yaml", help="Path to config file")
    args = parser.parse_args()

    with open(args.config, "r") as f:
        config = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    os.makedirs("outputs", exist_ok=True)

    # config values
    num_epochs_const = config["num_epochs_constant"]
    num_epochs_decay = config["num_epochs_decay"]
    num_epochs = num_epochs_const + num_epochs_decay
    learning_rate = config["learning_rate"]
    lambda_cycle = config["lambda_cycle"]
    b1, b2 = config["b1"], config["b2"]
    batch_size = config["batch_size"]
    buffer_size = config["buffer_size"]

    # data
    train_dataset = Horse2ZebraDataset("./data/horse2zebra", split="train")
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=2)

    test_dataset = Horse2ZebraDataset("./data/horse2zebra", split="test")
    test_loader = DataLoader(test_dataset, batch_size=6, shuffle=False)

    fixed_A, fixed_B = next(iter(test_loader))
    fixed_A, fixed_B = fixed_A.to(device), fixed_B.to(device)

    # networks
    # Generator A to B, Generator B to A, Discriminator for judging A, Discriminator for judging B
    G_AB = Generator().to(device)
    G_BA = Generator().to(device)
    D_A = Discriminator().to(device)
    D_B = Discriminator().to(device)

    for net in (G_AB, G_BA, D_A, D_B):
        net.apply(weights_init_normal)

    # optimizers
    optimizer_G = torch.optim.Adam(itertools.chain(G_AB.parameters(), G_BA.parameters()), lr=learning_rate, betas=(b1, b2))
    optimizer_D = torch.optim.Adam(itertools.chain(D_A.parameters(), D_B.parameters()), lr=learning_rate, betas=(b1, b2))

    # schedulers
    scheduler_G = torch.optim.lr_scheduler.LambdaLR(optimizer_G, lr_lambda=lambda epoch: 1.0 - max(0, epoch - num_epochs_const) / float(num_epochs_decay))
    scheduler_D = torch.optim.lr_scheduler.LambdaLR(optimizer_D, lr_lambda=lambda epoch: 1.0 - max(0, epoch - num_epochs_const) / float(num_epochs_decay))

    # image buffers
    buffer_A = ImageBuffer(buffer_size)
    buffer_B = ImageBuffer(buffer_size)

    start_time = time.time()

    # training
    for epoch in range(num_epochs):
        totals = {}
        for real_A, real_B in tqdm(train_loader, desc=f"Epoch {epoch+1}/{num_epochs}"):
            real_A = real_A.to(device)
            real_B = real_B.to(device)

            losses = train_step(G_AB, G_BA, D_A, D_B, real_A, real_B, optimizer_G, optimizer_D, buffer_A, buffer_B, lambda_cycle)

            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + value

        scheduler_G.step()
        scheduler_D.step()

        n = len(train_loader)
        summary = ", ".join(f"{name} = {value / n:.4f}" for name, value in totals.items())
        print(f"{summary}, lr = {optimizer_G.param_groups[0]['lr']:.6f}")

        save_cyclegan_images(G_AB, G_BA, fixed_A, fixed_B, epoch, output_dir="outputs")
        
    time_taken = time.time() - start_time
    print(f"Training completed in {int(time_taken // 60)} m, {int(time_taken % 60)} s.")
        
if __name__ == "__main__":
    main()
