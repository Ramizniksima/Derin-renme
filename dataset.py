import numpy as np
import torch
from torch.utils.data import Dataset

class SyntheticDeepfakeDataset(Dataset):
    def __init__(self, n_samples=150000, image_size=64, seed=42):
        self.n_samples = n_samples
        self.image_size = image_size
        self.rng = np.random.default_rng(seed)
        self.images = []
        self.labels = []
        self._generate()

    def _base_face(self):
        h = w = self.image_size
        y, x = np.ogrid[:h, :w]
        cx, cy = w // 2, h // 2
        img = np.zeros((h, w), dtype=np.float32)

        face = ((x-cx)**2 / 20**2 + (y-cy)**2 / 26**2) <= 1
        img[face] = 0.55

        eye1 = (x-(cx-8))**2 + (y-(cy-6))**2 <= 3**2
        eye2 = (x-(cx+8))**2 + (y-(cy-6))**2 <= 3**2
        img[eye1] = 0.25
        img[eye2] = 0.25

        mouth = ((y-(cy+10))**2 <= 1) & (np.abs(x-cx) < 10)
        img[mouth] = 0.25

        img += self.rng.normal(0, 0.04, size=(h, w)).astype(np.float32)
        return np.clip(img, 0, 1)

    def _add_fake_artifacts(self, img):
        h = w = self.image_size
        fake = img.copy()

        for _ in range(self.rng.integers(3, 7)):
            bx = self.rng.integers(8, w-12)
            by = self.rng.integers(8, h-12)
            bw = self.rng.integers(4, 10)
            bh = self.rng.integers(4, 10)
            fake[by:by+bh, bx:bx+bw] += self.rng.uniform(-0.35, 0.35)

        row = self.rng.integers(15, h-15)
        fake[row:row+2, :] += self.rng.uniform(0.15, 0.35)

        mask = self.rng.random((h, w)) < 0.04
        fake[mask] += self.rng.uniform(-0.5, 0.5)
        return np.clip(fake, 0, 1)

    def _generate(self):
        half = self.n_samples // 2
        for _ in range(half):
            self.images.append(self._base_face())
            self.labels.append(0)

        for _ in range(self.n_samples - half):
            img = self._base_face()
            self.images.append(self._add_fake_artifacts(img))
            self.labels.append(1)

        self.images = np.array(self.images, dtype=np.float32)
        self.labels = np.array(self.labels, dtype=np.float32)

        idx = self.rng.permutation(self.n_samples)
        self.images = self.images[idx]
        self.labels = self.labels[idx]

    def __len__(self):
        return self.n_samples

    def __getitem__(self, idx):
        x = torch.tensor(self.images[idx]).unsqueeze(0)
        y = torch.tensor(self.labels[idx]).float()
        return x, y
