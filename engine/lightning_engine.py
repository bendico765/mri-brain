import torch
import lightning as L
import torch.nn.functional as F
import matplotlib.pyplot as plt
import math

class LightningEngine(L.LightningModule):
	def __init__(self, model, loss_fn, lr: float = 1e-3):
		super().__init__()
		self.model = model
		self.loss_fn = loss_fn
		self.lr = lr

	def training_step(self, batch, batch_idx):
		x, y = batch
		output, (att4, att3, att2) = self.model(x)
		loss = self.loss_fn(output, y)

		return loss

	def validation_step(self, batch, batch_idx):
		x, y = batch
		output, (att4, att3, att2) = self.model(x)
		loss = self.loss_fn(output, y)

		self.log_dict(
			{
				"val_loss": loss,
				"step": float(self.current_epoch)
			},
			on_step=False,
			on_epoch=True,
		)

		def create_comparison_figure(
				image,
				gt_mask,
				pred_mask,
				attn_maps
		):
			"""
			image: numpy array (H, W, 3)
			gt_mask, pred_mask: numpy arrays (H, W)
			attn_maps: list of 3 numpy arrays, each (H, W)
			"""
			fig, axes = plt.subplots(2, 3, figsize=(20, 5))

			# Row 1: Original, Ground Truth, Prediction
			row1_items = [
				(image, "Original Image", "gray"),
				(gt_mask, "Ground truth mask", "gray"),
				(pred_mask, "Predicted mask", "gray")
			]

			for col, (img, title, cmap) in enumerate(row1_items):
				axes[0, col].imshow(img, cmap=cmap)
				axes[0, col].set_title(title, fontsize=12, fontweight="bold")
				axes[0, col].axis("off")

			# Row2 : three attention maps
			for col in range(3):
				axes[1, col].imshow(row1_items[0][0], cmap=row1_items[0][2])
				axes[1, col].imshow(attn_maps[col], cmap="jet", alpha=0.5)  # 'viridis' or 'jet' for heatmaps
				axes[1, col].set_title(f"Attention Map {col + 2}", fontsize=12)
				axes[1, col].axis("off")

			plt.tight_layout()
			return fig

		# saving images
		if batch_idx == 0:
			tb = self.logger.experiment
			_, _, w, h, d = x.shape

			# select one sample
			image = x[batch_idx, :, math.ceil(w / 2), :, :]

			# convert predictions to binary
			pred_mask = (output[batch_idx, :, math.ceil(w / 2), :, :] > 0.5).float()

			gt_mask = y[batch_idx, :, math.ceil(w / 2), :, :].float()

			"""
			# add_image expects format CHW, with images normalized in [0,1]
			combined_image = torch.stack([image, gt_mask, pred_mask], dim=0)
			grid = make_grid(combined_image, nrow=3)
			tb.add_image("MRI/Comparison", grid, self.current_epoch)
			"""
			"""
			tb.add_image("MRI/input", image, self.current_epoch)
			tb.add_image("MRI/ground_truth", gt_mask, self.current_epoch)
			tb.add_image("MRI/prediction", pred_mask, self.current_epoch)
			"""

			# upsample the attention maps
			att2_upsampled = F.interpolate(
				att2,
				size=x.shape[2:],
				mode='trilinear',
				align_corners=False
			)

			att3_upsampled = F.interpolate(
				att3,
				size=x.shape[2:],
				mode='trilinear',
				align_corners=False
			)

			att4_upsampled = F.interpolate(
				att4,
				size=x.shape[2:],
				mode='trilinear',
				align_corners=False
			)

			# normalize between 0 and 1 for visualization
			normalize_tensor = lambda t: (t - t.min()) / (t.max() - t.min())
			att2_upsampled = normalize_tensor(att2_upsampled)
			att3_upsampled = normalize_tensor(att3_upsampled)
			att4_upsampled = normalize_tensor(att4_upsampled)

			# keeping only central slice
			att2_upsampled = att2_upsampled[batch_idx, :, math.ceil(w / 2), :, :]
			att3_upsampled = att3_upsampled[batch_idx, :, math.ceil(w / 2), :, :]
			att4_upsampled = att4_upsampled[batch_idx, :, math.ceil(w / 2), :, :]
			fig = create_comparison_figure(
				image.cpu().numpy().T,
				gt_mask[0, :, :].cpu().numpy().T,
				pred_mask[0, :, :].cpu().numpy().T,
				attn_maps = [
					att2_upsampled[0, :, :].cpu().numpy().T,
					att3_upsampled[0, :, :].cpu().numpy().T,
					att4_upsampled[0, :, :].cpu().numpy().T
				]
			)
			tb.add_figure("MRI/sample", fig, self.current_epoch)
			plt.close(fig)

	def configure_optimizers(self):
		return torch.optim.Adam(
			self.parameters(),
			lr=self.lr
		)
