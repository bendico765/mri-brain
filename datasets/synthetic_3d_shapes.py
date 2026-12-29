import torch
from torch.utils.data import Dataset
import numpy as np

class Synthetic3DShapesDataset(Dataset):
	"""
	Lightweight 3D Synthetic Dataset (Outputs 4D tensors: 1, D, H, W)
	"""
	def __init__(self, num_samples=100, vol_size=64):
		self.num_samples = num_samples
		self.vol_size = vol_size

	def __len__(self):
		return self.num_samples

	def __getitem__(self, idx):
		vol = np.zeros((self.vol_size, self.vol_size, self.vol_size), dtype=np.float32)
		mask = np.zeros((self.vol_size, self.vol_size, self.vol_size), dtype=np.float32)

		# Draw a random target sphere (Foreground = 1)
		cz, cy, cx = np.random.randint(18, self.vol_size - 18, size=3)
		radius = np.random.randint(8, 14)
		z, y, x = np.ogrid[:self.vol_size, :self.vol_size, :self.vol_size]
		sphere = (x - cx)**2 + (y - cy)**2 + (z - cz)**2 <= radius**2
		vol[sphere] = 0.8
		mask[sphere] = 1.0

		# Draw a random distractor cube (Background = 0) to test 3D Attention Gates
		sz, sy, sx = np.random.randint(5, self.vol_size - 20, size=3)
		vol[sz:sz+12, sy:sy+12, sx:sx+12] = 0.5

		# Add slight 3D Gaussian noise
		vol += np.random.normal(0, 0.1, vol.shape).astype(np.float32)
		vol = np.clip(vol, 0, 1)

		# Return tensors with shape (1, D, H, W) -> DataLoader batches into (B, 1, D, H, W)
		return torch.tensor(vol).unsqueeze(0), torch.tensor(mask).unsqueeze(0)