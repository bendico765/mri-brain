from datasets.wmh import WMH
from datasets.atlas import ATLAS
import yaml
import shutil
import os
import argparse
import subprocess
from nnunetv2.paths import nnUNet_raw, nnUNet_preprocessed, nnUNet_results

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

# moving stratified splits to preprocessed folders
os.rename(f"{nnUNet_preprocessed}/Dataset001_WMH/splits_final.json", f"{nnUNet_preprocessed}/Dataset001_WMH/splits_final.json.backup")
shutil.copy2(f"{nnUNet_raw}/Dataset001_WMH/splits_final.json", f"{nnUNet_preprocessed}/Dataset001_WMH/splits_final.json")

os.rename(f"{nnUNet_preprocessed}/Dataset002_ATLAS_v2/splits_final.json", f"{nnUNet_preprocessed}/Dataset002_ATLAS_v2/splits_final.json.backup")
shutil.copy2(f"{nnUNet_raw}/Dataset002_ATLAS_v2/splits_final.json", f"{nnUNet_preprocessed}/Dataset002_ATLAS_v2/splits_final.json")