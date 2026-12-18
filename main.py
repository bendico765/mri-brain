from datasets.wmh import WMH
from datasets.atlas import ATLAS
import yaml
import shutil
from pathlib import Path
from tqdm import tqdm
import json
import nibabel as nib
import numpy as np
import argparse
import subprocess
from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed, nnUNet_results

def combineWMHandATLAS(WMH_folder_path: str, ATLAS_folder_path: str):
	combined_folder_path = f"{nnUNet_raw}/Dataset003_Combined"

	# create combined folder
	imagesTr_path = f"{combined_folder_path}/imagesTr"
	imagesTs_path = f"{combined_folder_path}/imagesTs"
	labelsTr_path = f"{combined_folder_path}/labelsTr"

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

	# generating the cross validation split file, based on the WMH and ATLAS split files
	with open(f"{WMH_folder_path}/splits_final.json", 'r') as wmh_file, open(f"{ATLAS_folder_path}/splits_final.json",
	                                                                         'r') as atlas_file:
		wmh_splits, atlas_splits = json.load(wmh_file), json.load(atlas_file)

	combined_splits = wmh_splits[:]
	for i in range(5):
		combined_splits[i]["train"].extend(atlas_splits[i]["train"])
		combined_splits[i]["val"].extend(atlas_splits[i]["val"])

	# saving splits file
	with open(f"{combined_folder_path}/splits_final.json", 'w') as fp:
		json.dump(combined_splits, fp, indent=4)

	# creating the manifest
	dataset_manifest = {
		"channel_names": {
			"0": "T1",
			"1": "FLAIR",  # o robust qui?
		},
		"labels": {
			"background": 0,
			"lesion": 1,
			"white matter hyperintensity": 2
		},
		"numTraining": len(combined_splits[0]["train"]) + len(combined_splits[0]["val"]),
		"file_ending": ".nii.gz",
	}

	with open(f"{combined_folder_path}/dataset.json", 'w') as fp:
		json.dump(dataset_manifest, fp, indent=4)

	# transferring the WMH training data in the nnUNet folder
	# copy T1w and FLAIR
	for file in tqdm(list(Path(f"{WMH_folder_path}/imagesTr").iterdir()), desc="Copying WMH T1w and FLAIRs"):
		if file.is_file():
			shutil.copy2(file, f"{combined_folder_path}/imagesTr/{file.name}")

	# copy segmentation masks
	for file in tqdm(list(Path(f"{WMH_folder_path}/labelsTr").iterdir()), desc="Copying WMH segmentation masks"):
		if file.is_file():
			segmentation_nib = nib.load(file)
			segmentation_array = segmentation_nib.get_fdata()

			# change the labels for white matter hyperintensities
			segmentation_array[segmentation_array == 1] = 2

			nib.save(
				nib.Nifti1Image(segmentation_array, affine=segmentation_nib.affine, header=segmentation_nib.header),
				f"{combined_folder_path}/labelsTr/{file.name}"
			)

	# transferring the ATLAS training data in the nnUNet folder
	for file in tqdm(list(Path(f"{ATLAS_folder_path}/imagesTr").iterdir()), desc="Copyng ATLAS T1w and FLAIRs"):
		if file.is_file():
			# copy t1w
			shutil.copy2(file, f"{combined_folder_path}/imagesTr/{file.name}")

			# create an empty flair
			segmentation_nib = nib.load(file)
			segmentation_array = segmentation_nib.get_fdata()

			flair_filename = file.name.replace("0000.nii.gz", "0001.nii.gz")
			nib.save(
				nib.Nifti1Image(np.zeros(segmentation_array.shape), affine=segmentation_nib.affine,
				                header=segmentation_nib.header),
				f"{combined_folder_path}/imagesTr/{flair_filename}"
			)

	# copy segmentation masks
	for file in tqdm(list(Path(f"{ATLAS_folder_path}/labelsTr").iterdir()), desc="Copying ATLAS segmentation masks"):
		if file.is_file():
			shutil.copy2(file, f"{combined_folder_path}/labelsTr/{file.name}")

parser = argparse.ArgumentParser()

parser.add_argument("--config", type=str, default="config.yaml")

# load configuration
args, remaining = parser.parse_known_args()
with open(args.config, "r") as f:
	config = yaml.safe_load(f)

# Define arguments using configuration values as defaults
parser.add_argument("--wmh_dataset_root_path", type=str, default=config["wmh_dataset_root_path"])
parser.add_argument("--atlas_dataset_root_path", type=str, default=config["atlas_dataset_root_path"])
parser.add_argument("--wmh_preprocessed_path", type=str, default=config["wmh_preprocessed_path"])
parser.add_argument("--t1w_reference_template_filepath", type=str, default=config["t1w_reference_template_filepath"])
parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="gpu")

args = parser.parse_args()

# assigning arguments to variables
wmh_dataset_root_path = args.wmh_dataset_root_path
atlas_dataset_root_path = args.atlas_dataset_root_path
wmh_preprocessed_path = args.wmh_preprocessed_path
t1w_reference_template_filepath = args.t1w_reference_template_filepath
device = args.device

print("#" * 20)
print("### PREPROCESS WMH DATASET")
print("#" * 20)
WMH.preprocess_dataset(
	output_dir_filepath=wmh_preprocessed_path,
	dataset_root_path=wmh_dataset_root_path,
	template_t1w_filepath=t1w_reference_template_filepath,
	device=device
)
print()

print("#" * 20)
print("### FORMAT WMH TO NNUNET FORMAT")
print("#" * 20)
WMH.wmh_preprocessed2nnunet(
	wmh_original_path=wmh_dataset_root_path,
	wmh_preprocessed_path=wmh_preprocessed_path,
	nnUNet_raw_path=nnUNet_raw,
	nnUNet_dataset_id="001"
)
print()

print("#" * 20)
print("### PREPROCESS WMH DATASET")
print("#" * 20)
command = [
	"nnUNetv2_plan_and_preprocess",
	"-d", "001",
	"-c", "2d", "3d_fullres",
	"--verify_dataset_integrity"
]
subprocess.run(command, check=True)
print()

print("#" * 20)
print("### FORMAT ATLAS TO NNUNET FORMAT")
print("#" * 20)
ATLAS.atlas2nnunet(
	dataset_root_path=atlas_dataset_root_path,
	nnUNet_raw_path=nnUNet_raw,
	nnUNet_dataset_id="002"
)
print()

print("#" * 20)
print("### PREPROCESS ATLAS DATASET")
print("#" * 20)
command = [
	"nnUNetv2_plan_and_preprocess",
	"-d", "002",
	"-c", "2d", "3d_fullres",
	"--verify_dataset_integrity"
]
subprocess.run(command, check=True)
print()

print("#" * 20)
print("### CREATE COMBINED NNUNET DATASET")
print("#" * 20)
combineWMHandATLAS(f"{nnUNet_raw}/Dataset001_WMH", f"{nnUNet_raw}/Dataset002_ATLAS_v2")
print()