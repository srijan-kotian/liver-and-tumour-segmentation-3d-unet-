import os
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

import torch
import yaml
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'pytorch-3dunet'))

from pytorch3dunet.datasets.hdf5 import LazyHDF5Dataset
from pytorch3dunet.unet3d.model import UNet3D

config_path = 'pytorch-3dunet/resources/3DUnet_multiclass/train_config.yaml'
with open(config_path, 'r') as f:
    config = yaml.safe_load(f)

output = []
output.append("Testing Model + Dataset Integration")

model_config = config['model']
model = UNet3D(
    in_channels=model_config['in_channels'],
    out_channels=model_config['out_channels'],
    final_sigmoid=model_config['final_sigmoid'],
    f_maps=model_config['f_maps'],
    layer_order=model_config['layer_order'],
    num_groups=model_config['num_groups'],
    is_segmentation=model_config['is_segmentation']
)
output.append(f"Model created: {model.__class__.__name__}")

train_config = config['loaders']['train']
dataset = LazyHDF5Dataset(
    file_path='LITS17_CLEAN_H5/lits_0.h5',
    phase='train',
    slice_builder_config=train_config['slice_builder'],
    transformer_config=train_config['transformer'],
    raw_internal_path=config['loaders']['raw_internal_path'],
    label_internal_path=config['loaders']['label_internal_path']
)

output.append(f"Dataset patches: {len(dataset)}")

raw_patch, label_patch = dataset[0]
output.append(f"Raw patch: {raw_patch.shape}, Label: {label_patch.shape}")

raw_tensor = torch.from_numpy(raw_patch).unsqueeze(0)
with torch.no_grad():
    output_model = model(raw_tensor)
    
output.append(f"Output shape: {output_model.shape}")

with open('test_output.txt', 'w') as f:
    f.write('\n'.join(output))

