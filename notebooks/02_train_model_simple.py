from example_policies import lerobot_patches
lerobot_patches.apply_patches()

import pathlib

# TODO: Set the path to your converted dataset directory.
DATA_DIR = pathlib.Path("../data/lr-sample/")


# Select one of the following configurations
from example_policies.config_factory import act_config, diffusion_config, smolvla_config, pi05_openpi_config

# cfg = act_config(DATA_DIR, batch_size=8)
# cfg = smolvla_config(DATA_DIR, batch_size=8, pretrained_actions=True)
cfg = pi05_openpi_config(DATA_DIR, batch_size=8, pretrained_actions=True)

from example_policies.train import train

train(cfg)