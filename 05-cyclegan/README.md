# CycleGAN

Implementation of **Unpaired Image-to-Image Translation using Cycle-Consistent Adversarial Networks**[^1] (CycleGAN) in PyTorch, trained on the horse2zebra dataset to translate horses into zebras and zebras into horses. Unlike pix2pix, no paired examples are needed: the model learns a mapping between two image domains from two unrelated image collections, using a cycle-consistency loss to keep the translation meaningful.

## To-dos

- [ ] Implement identity loss

## How to run

Download and extract the dataset (see [Dataset](#dataset)), then run:

```bash
python train.py --config config.yaml
```

Example `config.yaml`:

```yaml
num_epochs_constant: 100
num_epochs_decay: 100
learning_rate: 0.0002
lambda_cycle: 10
b1: 0.5
b2: 0.999
batch_size: 1
buffer_size: 50
```

## Dataset

Trained on the horse2zebra dataset released with the CycleGAN paper[^1], which contains images of wild horses and zebras collected from ImageNet. The dataset can be downloaded from `http://efrosgans.eecs.berkeley.edu/cyclegan/datasets/horse2zebra.zip`. It is not included in this repository, and it is expected at `./data/horse2zebra` with the following folders:

| Folder | Content |
|--------|---------|
| `trainA`, `testA` | Horses (domain A) |
| `trainB`, `testB` | Zebras (domain B) |

Data preprocessing:

- The two domains are **unpaired**. For each horse image (selected by index), a zebra image is sampled uniformly at random during training. One epoch is therefore one pass over the horse images.
- On the training split, each image gets its own random jitter: resize to 286x286, random crop to 256x256, and random horizontal flip.
- On the test split, no augmentation is applied, and the zebra image is selected as `index % number of zebra images`, so the test pairs are fixed.
- Pixel values are normalized to the range \[-1, 1\] with a mean and standard deviation of 0.5 per channel to match the generator's Tanh output.

## Network Architecture

The model has two generators and two discriminators.

| Network | Mapping | Role |
|---------|---------|------|
| Generator `G_AB` | A → B (horse → zebra) | ResNet generator |
| Generator `G_BA` | B → A (zebra → horse) | ResNet generator |
| Discriminator `D_A` | real A images vs. outputs of `G_BA` | 70x70 PatchGAN |
| Discriminator `D_B` | real B images vs. outputs of `G_AB` | 70x70 PatchGAN |

### Generator

Both generators use the ResNet architecture of Johnson et al.[^3] with instance normalization and reflection padding. In the notation of the paper, it is `c7s1-64, d128, d256, R256 x 9, u128, u64, c7s1-3`. Shapes below are for 256x256 images.

| Layer | Output shape | Notes |
|-------|--------------|-------|
| Input | 3x256x256 | |
| ReflectionPad(3) + Conv(k=7, s=1) + InstanceNorm + ReLU | 64x256x256 | `c7s1-64` |
| Conv(k=3, s=2, p=1) + InstanceNorm + ReLU | 128x128x128 | `d128`, downsampling |
| Conv(k=3, s=2, p=1) + InstanceNorm + ReLU | 256x64x64 | `d256`, downsampling |
| Residual block x 9 | 256x64x64 | `R256`, see below |
| ConvTranspose(k=3, s=2, p=1, output_padding=1) + InstanceNorm + ReLU | 128x128x128 | `u128` |
| ConvTranspose(k=3, s=2, p=1, output_padding=1) + InstanceNorm + ReLU | 64x256x256 | `u64` |
| ReflectionPad(3) + Conv(k=7, s=1) + Tanh | 3x256x256 | `c7s1-3`, output in \[-1, 1\] |

**Residual block:** ReflectionPad(1) → Conv(k=3) → InstanceNorm → ReLU → ReflectionPad(1) → Conv(k=3) → InstanceNorm, with the block input added to the output.

### Discriminator

A 70x70 PatchGAN[^5] takes a single image (no conditioning input, unlike pix2pix) and outputs a 30x30 map of scores, each judging whether a 70x70 patch is real. The final loss is averaged over all patches.

| Layer | Output shape | Notes |
|-------|--------------|-------|
| Input | 3x256x256 | |
| Conv(k=4, s=2, p=1) + LeakyReLU(0.2) | 64x128x128 | No InstanceNorm on the first layer |
| Conv(k=4, s=2, p=1) + InstanceNorm + LeakyReLU(0.2) | 128x64x64 | |
| Conv(k=4, s=2, p=1) + InstanceNorm + LeakyReLU(0.2) | 256x32x32 | |
| Conv(k=4, s=1, p=1) + InstanceNorm + LeakyReLU(0.2) | 512x31x31 | |
| Conv(k=4, s=1, p=1) | 1x30x30 | Patch scores (no Sigmoid) |

### Weight Initialization

Weights of all convolutional and transposed convolutional layers are drawn from $\mathcal{N}(0, 0.02)$. Instance normalization layers have no learnable parameters.

### Loss and Optimizer

**Adversarial loss:** the least-squares GAN loss[^2] is used instead of binary cross entropy, which gives more stable gradients. For the mapping $G: A \to B$ with discriminator $D_B$:

$$\mathcal{L}_{GAN}(G) = \mathbb{E}_{a}\left[(D_B(G(a)) - 1)^2\right], \quad \mathcal{L}_{D_B} = \tfrac{1}{2}\left(\mathbb{E}_{b}\left[(D_B(b) - 1)^2\right] + \mathbb{E}_{a}\left[D_B(G(a))^2\right]\right)$$

The same applies to $F: B \to A$ with $D_A$. The discriminator loss is multiplied by 0.5, as in the paper, which slows down the discriminator relative to the generators.

**Cycle-consistency loss:** an L1 loss between each input and its reconstruction after a full cycle:

$$\mathcal{L}_{cyc} = \lVert G_{BA}(G_{AB}(a)) - a \rVert_1 + \lVert G_{AB}(G_{BA}(b)) - b \rVert_1$$

**Generator objective:** $\mathcal{L}_G = \mathcal{L}_{GAN}(G_{AB}) + \mathcal{L}_{GAN}(G_{BA}) + \lambda \cdot \mathcal{L}_{cyc}$ with $\lambda = 10$. The optional identity loss from the paper is not used.

**Optimizer:** the two generators share one Adam optimizer, and the two discriminators share another, each with learning rate 0.0002, beta1 0.5 and beta2 0.999. The batch size is 1. The learning rate is kept constant for `num_epochs_constant` epochs and then decayed linearly to zero over `num_epochs_decay` epochs, with the schedulers stepped once per epoch.

**Image buffer:** each discriminator is updated with a history of 50 previously generated images[^4] instead of only the latest ones, which reduces oscillation during training. The buffer returns the new image or, with 50% probability, a random older image that is replaced by the new one.

## Training Loop

Each iteration processes one horse image and one zebra image. The generators are updated first, followed by the discriminators.

### Generator Training Step

1. Translate both images: $\text{fake}_B = G_{AB}(a)$ and $\text{fake}_A = G_{BA}(b)$.
2. Compute the least-squares adversarial loss of both translations against the label `1`, using `D_B` for `fake_B` and `D_A` for `fake_A`.
3. Translate back and compute the cycle-consistency loss: $G_{BA}(\text{fake}_B)$ against $a$, and $G_{AB}(\text{fake}_A)$ against $b$.
4. Add the losses as $\mathcal{L}_{GAN} + \lambda \cdot \mathcal{L}_{cyc}$ and update **both generators together**. They have to be updated together, because the cycle loss passes through both networks, so their gradients depend on each other. The fake images are not detached in this step.

### Discriminator Training Step

1. Pass the generated images through the corresponding image buffer, which returns detached images.
2. Compute the loss of `D_A` on real A images (label `1`) and buffered fake A images (label `0`), and the loss of `D_B` on real B images and buffered fake B images.
3. Each loss is multiplied by 0.5. Since the two discriminator losses share no parameters, they are summed and updated with a single backward pass and optimizer step.

### Sample Visualization

After each epoch, the generators are run on a fixed set of 6 horse and 6 zebra test images. The results are saved as a grid with one example per row and three columns: the real image, its translation, and the reconstruction after a full cycle. The horse to zebra examples are on top, and the zebra to horse examples are below. Using the same test images every epoch makes it possible to follow the improvement over training. The reconstruction column should look nearly identical to the real image, even in early epochs.

## Deviations from the Original Paper

1. The generator applies a Tanh to the output, and Adam uses beta1 of 0.5. Neither is specified in the paper's text, and both follow common practice for this model.
2. The last PatchGAN convolution before the output layer uses stride 1. The paper's appendix describes stride 2 for all layers, but that would give a larger receptive field than 70x70, so the stride follows the 70x70 PatchGAN definition from pix2pix[^5].
3. The identity loss is not used, as the paper does not use it for the horse to zebra task.
4. Data augmentation uses resize to 286x286 followed by a random crop to 256x256 and a random flip.

## References

[^1]: Zhu, Jun-Yan, et al. "Unpaired image-to-image translation using cycle-consistent adversarial networks." Proceedings of the IEEE International Conference on Computer Vision (2017).
[^2]: Mao, Xudong, et al. "Least squares generative adversarial networks." Proceedings of the IEEE International Conference on Computer Vision (2017).
[^3]: Johnson, Justin, Alexandre Alahi, and Li Fei-Fei. "Perceptual losses for real-time style transfer and super-resolution." European Conference on Computer Vision (2016).
[^4]: Shrivastava, Ashish, et al. "Learning from simulated and unsupervised images through adversarial training." Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (2017).
[^5]: Isola, Phillip, et al. "Image-to-image translation with conditional adversarial networks." Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition (2017).
