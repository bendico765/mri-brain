from datasets.synthetic_3d_shapes import Synthetic3DShapesDataset
from torch.utils.data import DataLoader, TensorDataset, Subset, Dataset
import torch
from engine import LightningEngine
from models import AttentionUNet
from loss import DiceLoss3D
from lightning.pytorch.loggers import CSVLogger, TensorBoardLogger
import lightning as L
import argparse

g = torch.Generator()
g.manual_seed(30)

if __name__ == "__main__":
	parser = argparse.ArgumentParser()

	parser.add_argument("--log_dir", type=str, help="path to logs directory", required=True)
	parser.add_argument("--experiment_name", type=str, help="name of experiment", required=True)
	parser.add_argument("--epochs", type=int, help="number of epochs", default=10)

	args = parser.parse_args()
	log_dir = args.log_dir
	experiment_name = args.experiment_name
	epochs = args.epochs
	# log_dir = "/run/media/gianluca/Hard_drive/MRI brain/mri-brain/logs"
	# experiment_name = "attention_unet_synth_circles"
	batch_size = 4

	model = AttentionUNet(n_classes=1, in_channels=1)

	train_dataset = Synthetic3DShapesDataset(num_samples=50, vol_size=64)
	val_dataset = Synthetic3DShapesDataset(num_samples=20, vol_size=64)

	train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, generator=g)
	val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=True, generator=g)

	mymodel = LightningEngine(
		model=model,
		loss_fn=DiceLoss3D()
	)

	# Initialize TensorBoard logger
	tb_logger = TensorBoardLogger(
		save_dir=log_dir,
		name=experiment_name
	)

	csv_logger = CSVLogger(
		save_dir=log_dir,
		name=experiment_name,
		version=tb_logger.version
	)

	# Run training and validation automatically
	trainer = L.Trainer(
		max_epochs=epochs,
		logger=[tb_logger, csv_logger]
	)

	# training
	trainer.fit(
		model=mymodel,
		train_dataloaders=train_loader,
		val_dataloaders=val_loader
	)

	# evaluate using the best checkpoint
	results = trainer.validate(
		model=mymodel,
		dataloaders=val_loader,
		ckpt_path="best"
	)