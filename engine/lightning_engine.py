import torch
import lightning as L
import torch.nn.functional as F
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

		self.log(
			"train_loss",
			loss,
			on_step=True,
			on_epoch=False,
			prog_bar=True
		)

		return loss

	def validation_step(self, batch, batch_idx):
		x, y = batch
		output, (att4, att3, att2) = self.model(x)
		loss = self.loss_fn(output, y)

		self.log(
			"val_loss",
			loss,
			on_step=False,
			on_epoch=True,
			prog_bar=True
		)

		# saving images
		if batch_idx == 0:
			tb = self.logger.experiment
			_, _, w, h, d = x.shape

			# select one sample
			image = x[batch_idx, :, math.ceil(w / 2), :, :]

			# convert predictions to binary
			pred_mask = (output[batch_idx, :, math.ceil(w / 2), :, :] > 0.5).float()

			gt_mask = y[batch_idx, :, math.ceil(w / 2), :, :].float()

			# add_image expects format CHW, with images normalized in [0,1]
			tb.add_image("MRI/input", image, self.current_epoch)
			tb.add_image("MRI/ground_truth", gt_mask, self.current_epoch)
			tb.add_image("MRI/prediction", pred_mask, self.current_epoch)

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

			tb.add_image("MRI/attention/attention2", att2_upsampled[batch_idx, :, math.ceil(w / 2), :, :], self.current_epoch)
			tb.add_image("MRI/attention/attention3", att3_upsampled[batch_idx, :, math.ceil(w / 2), :, :], self.current_epoch)
			tb.add_image("MRI/attention/attention4", att4_upsampled[batch_idx, :, math.ceil(w / 2), :, :], self.current_epoch)

	def configure_optimizers(self):
		return torch.optim.Adam(
			self.parameters(),
			lr=self.lr
		)