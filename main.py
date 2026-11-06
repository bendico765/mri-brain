from datasets.wmh import WMH
from datasets.atlas import ATLAS
import yaml
import argparse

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
parser.add_argument("--nnUNet_raw_path", type=str, default=config["nnunet_raw_path"])
parser.add_argument("--t1w_reference_template_filepath", type=str, default=config["t1w_reference_template_filepath"])
parser.add_argument("--device", type=str, choices=["cpu", "cuda"], default="gpu")

args = parser.parse_args()

# assigning arguments to variables
wmh_dataset_root_path = args.wmh_dataset_root_path
atlas_dataset_root_path = args.atlas_dataset_root_path
wmh_preprocessed_path = args.wmh_preprocessed_path
nnUNet_raw_path = args.nnUNet_raw_path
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

print("#" * 20)
print("### FORMAT WMH TO NNUNET FORMAT")
print("#" * 20)
WMH.wmh_preprocessed2nnunet(
	wmh_original_path=wmh_dataset_root_path,
	wmh_preprocessed_path=wmh_preprocessed_path,
	nnUNet_raw_path=nnUNet_raw_path,
	nnUNet_dataset_id="001"
)

print("#" * 20)
print("### FORMAT ATLAS TO NNUNET FORMAT")
print("#" * 20)
ATLAS.atlas2nnunet(
	dataset_root_path=atlas_dataset_root_path,
	nnUNet_raw_path=nnUNet_raw_path,
	nnUNet_dataset_id="002"
)
