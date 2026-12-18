import torch
from pathlib import Path
import pandas as pd
import json
from tqdm import tqdm
import shutil
import nibabel as nib
import numpy as np
from sklearn.model_selection import StratifiedKFold


class ATLAS(torch.utils.data.Dataset):
	@staticmethod
	def get_stratified_cross_validation_splits(
			dataset_root_path: str,
			n_splits: int
	) -> list:
		"""
		Returns the specified number of splits of ATLAS dataset for cross validation, stratifyng on
		the site field
		"""
		atlas_df = ATLAS.get_metadata(dataset_root_path)
		atlas_df = atlas_df[atlas_df["DATASET"] != "ATLAS3"].dropna(subset=["SESSION ID"])

		X = atlas_df["SESSION ID"]
		y = atlas_df["SITE"]

		skf = StratifiedKFold(n_splits=n_splits)

		return [(train_index, test_index) for (train_index, test_index) in skf.split(X, y)]

	@staticmethod
	def get_metadata(data_folder_path: str) -> pd.DataFrame:
		root_dir = Path(f"{data_folder_path}/ATLAS3_Training_Preprocessed")

		entries = []
		for cohort_dir in sorted([ p for p in root_dir.iterdir() if p.is_dir() ]):
			for subject_dir in sorted([p for p in cohort_dir.iterdir()]):
				if not subject_dir.is_dir():
					continue

				t1w_filepath, mask_filepath, metadata_filepath = None, None, None
				subject_scans_path = subject_dir / "ses-1" / "anat"
				for f in subject_scans_path.iterdir():
					if "T1w" in f.name:
						t1w_filepath = str(f).replace(f"{data_folder_path}/", "")
						continue
					if "lesion_mask" in f.name:
						mask_filepath = str(f).replace(f"{data_folder_path}/", "")
						continue
					if "metadata" in f.name:
						metadata_filepath = str(f).replace(f"{data_folder_path}/", "")
						continue

				# check whether the files exist but are empty
				if Path(f"{data_folder_path}/{t1w_filepath}").stat().st_size == 0 or Path(f"{data_folder_path}/{mask_filepath}").stat().st_size == 0:
					continue

				df = pd.read_csv(f"{data_folder_path}/{metadata_filepath}")
				if len(df) != 0:
					session_id = df.iloc()[0]["SESSION_ID"]
					atlas2_dataset = df.iloc()[0]["ATLAS2_DATASET"]
					days_post_stroke = df.iloc()[0]["DAYS_POST_STROKE"]
					chronicity = df.iloc()[0]["CHRONICITY"]
					site = df.iloc()[0]["SITE"]
				else:
					session_id, atlas2_dataset, days_post_stroke, chronicity, site = None, None, None, None, None

				entries.append(
					(session_id, atlas2_dataset, days_post_stroke, chronicity, site, t1w_filepath, mask_filepath))

		return pd.DataFrame(
			entries,
			columns=[
				"SESSION ID",
				"DATASET",
				"DAYS POST STROKE",
				"CHRONICITY",
				"SITE",
				"T1W FILEPATH",
				"SEGMENTATION FILEPATH"
			])

	@staticmethod
	def atlas2nnunet(
			dataset_root_path: str,
			nnUNet_raw_path: str,
			nnUNet_dataset_id: str
	):
		imagesTr_path = f"{nnUNet_raw_path}/Dataset{nnUNet_dataset_id}_ATLAS_v2/imagesTr"
		imagesTs_path = f"{nnUNet_raw_path}/Dataset{nnUNet_dataset_id}_ATLAS_v2/imagesTs"
		labelsTr_path = f"{nnUNet_raw_path}/Dataset{nnUNet_dataset_id}_ATLAS_v2/labelsTr"
		# creating folders for samples
		Path(imagesTr_path).mkdir(parents=True, exist_ok=True)
		Path(imagesTs_path).mkdir(parents=True, exist_ok=True)
		Path(labelsTr_path).mkdir(parents=True, exist_ok=True)

		# Loop through the items and delete files
		for item in Path(imagesTr_path).iterdir():
			if item.is_file():
				item.unlink()

		for item in Path(imagesTs_path).iterdir():
			if item.is_file():
				item.unlink()

		for item in Path(labelsTr_path).iterdir():
			if item.is_file():
				item.unlink()

		df = ATLAS.get_metadata(dataset_root_path)
		df.dropna(subset="DATASET", inplace=True)
		df = df[df["DATASET"] != "ATLAS3"]  # dropping ATLAS3 samples

		# sampling training and testing data
		#training_df = df[(df["DATASET"] == "Training") | (df["DATASET"] == "Training_ATLAS2")]
		#testing_df = df[(df["DATASET"] == "Testing") | (df["DATASET"] == "Testing_ATLAS2")]

		# generating the cross validation splits file, stratified on acquisition site
		folds = [
			{
				"train": ("ATLAS_" + df["SESSION ID"].reset_index(drop=True)[train_indexes]).tolist(),
				"val": ("ATLAS_" + df["SESSION ID"].reset_index(drop=True)[val_indexes]).tolist()
			}
			for (train_indexes, val_indexes) in ATLAS.get_stratified_cross_validation_splits(dataset_root_path, 5)
		]

		# saving splits file
		with open(f"{nnUNet_raw_path}/Dataset{nnUNet_dataset_id}_ATLAS_v2/splits_final.json", 'w') as fp:
			json.dump(folds, fp, indent=4)

		# creating the manifest
		dataset_manifest = {
			"channel_names": {
				"0": "T1",
			},
			"labels": {
				"background": 0,
				"lesion": 1
			},
			"numTraining": len(df),
			"file_ending": ".nii.gz",
		}

		with open(f"{nnUNet_raw_path}/Dataset{nnUNet_dataset_id}_ATLAS_v2/dataset.json", 'w') as fp:
			json.dump(dataset_manifest, fp, indent=4)

		# transferring the training data in the nnUNet folder
		# for _, (_, row) in tqdm(enumerate(training_df.iterrows()), total=len(training_df)):
		for _, (_, row) in tqdm(enumerate(df.iterrows()), total=len(df)):
			session_id = row["SESSION ID"]

			t1w_output_filename = f"ATLAS_{session_id}_0000.nii.gz"  # {CASE_IDENTIFIER}_{XXXX}.{FILE_ENDING}
			segmentation_output_filename = f"ATLAS_{session_id}.nii.gz"  # {CASE_IDENTIFIER}.{FILE_ENDING}

			t1w_source_filepath = f'{dataset_root_path}/{row["T1W FILEPATH"]}'
			segmentation_source_filepath = f'{dataset_root_path}/{row["SEGMENTATION FILEPATH"]}'

			shutil.copy2(t1w_source_filepath, f"{imagesTr_path}/{t1w_output_filename}")
			shutil.copy2(segmentation_source_filepath, f"{labelsTr_path}/{segmentation_output_filename}")

			# creating void FLAIR image
			"""
			t1w_nib = nib.load(t1w_source_filepath)
			zero_array = np.zeros(t1w_nib.shape)

			nib.save(
				nib.Nifti1Image(zero_array, affine=t1w_nib.affine, header=t1w_nib.header),
				f"{imagesTr_path}/ATLAS_{session_id}_0001.nii.gz"
			)
			"""


	def __init__(self):
		super().__init__()

	def __len__(self):
		return 0

	def __getitem__(self, idx):
		pass