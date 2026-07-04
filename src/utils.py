"""
Utils for WideResNet training on CIFAR-10/100.
Includes RandAugment, Cutout, and CutMix data augmentation helpers.
"""
import torch
import numpy as np
from torchvision import transforms
from PIL import Image

# ========================================
# 1. RandAugment (torchvision >= 0.10.0)
# ========================================
class RandAugment:
    """
    Wrapper for torchvision.transforms.RandAugment.
    Applies random augmentations (e.g., rotation, shear, color jitter) to images.
    """
    def __init__(self, num_ops=2, magnitude=9, fill=128):
        """
        Args:
            num_ops (int): Number of augmentation operations to apply.
            magnitude (int): Strength of the augmentations.
            fill (int): Fill pixel value for areas outside the image.
        """
        self.transform = transforms.RandAugment(
            num_ops=num_ops,
            magnitude=magnitude,
            fill=fill
        )

    def __call__(self, img):
        return self.transform(img)


# ========================================
# 2. Cutout (regularization)
# ========================================
class Cutout:
    """
    Randomly mask out one or more square patches from a tensor image.
    This version operates on a tensor and is suitable for use after ToTensor().
    """
    def __init__(self, n_holes=1, length=16):
        """
        Args:
            n_holes (int): Number of patches to cut out.
            length (int): The length (in pixels) of each square patch.
        """
        self.n_holes = n_holes
        self.length = length

    def __call__(self, img):
        """
        Args:
            img (Tensor): Tensor image of size (C, H, W).
        Returns:
            Tensor: Image with n_holes of dimension length x length cut out.
        """
        h = img.size(1)
        w = img.size(2)
        mask = np.ones((h, w), np.float32)
        for n in range(self.n_holes):
            y = np.random.randint(h)
            x = np.random.randint(w)
            y1 = np.clip(y - self.length // 2, 0, h)
            y2 = np.clip(y + self.length // 2, 0, h)
            x1 = np.clip(x - self.length // 2, 0, w)
            x2 = np.clip(x + self.length // 2, 0, w)
            mask[y1: y2, x1: x2] = 0.
        mask = torch.from_numpy(mask)
        mask = mask.expand_as(img)
        img = img * mask
        return img


# ========================================
# 3. CutMix (data augmentation)
# ========================================
def cutmix_data(x, y, alpha=1.0, use_cuda=True):
    """
    Applies CutMix augmentation to a batch of images and labels.
    
    Args:
        x (Tensor): Batch of images (B, C, H, W).
        y (Tensor): Batch of labels (B,).
        alpha (float): Beta distribution parameter for λ.
        use_cuda (bool): Whether to move index tensor to GPU.
    
    Returns:
        mixed_x (Tensor): Mixed images.
        y_a (Tensor): Labels for first set.
        y_b (Tensor): Labels for second set.
        lam (float): λ value used for mixing.
    """
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1.0

    batch_size = x.size(0)
    index = torch.randperm(batch_size)
    
    if use_cuda and torch.cuda.is_available():
        index = index.cuda()

    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    
    return mixed_x, y_a, y_b, lam


# ========================================
# 4. Augmentation Pipeline Builder
# ========================================
def get_augmentation(normalize=True, augment=True, cifar_variant='cifar10'):
    """
    Builds a torchvision transform pipeline for training.
    """
    transform_list = []
    if augment:
        transform_list.append(transforms.RandomCrop(32, padding=4))
        transform_list.append(transforms.RandomHorizontalFlip())
        transform_list.append(transforms.RandAugment(num_ops=2, magnitude=9))

    transform_list.append(transforms.ToTensor())

    if augment:
        # Cutout is applied after converting to a tensor
        transform_list.append(Cutout(n_holes=1, length=16))

    if normalize:
        if cifar_variant == 'cifar10':
            # Mean and std for CIFAR-10
            mean = [0.4914, 0.4822, 0.4465]
            std = [0.2023, 0.1994, 0.2010]
        else:
            # Mean and std for CIFAR-100
            mean = [0.5071, 0.4867, 0.4408]
            std = [0.2675, 0.2565, 0.2761]
        transform_list.append(transforms.Normalize(mean, std))

    return transforms.Compose(transform_list)