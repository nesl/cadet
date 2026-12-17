"""Write a NAVSIM split's agent observations as a CADET planning manifest.

Runs in the NAVSIM environment (it imports the devkit); CADET itself never does.
One sample per planner call, in the devkit's own order: the first-stage scenes,
then the reactive second-stage scenes.

Usage: export_observations.py SPLIT OUT_DIR
(the devkit's OPENSCENE_DATA_ROOT and the split's log / sensor paths are read
from the environment variables named in the devkit's install guide, plus
NAVSIM_LOG_PATH, NAVSIM_SENSOR_PATH, NAVSIM_SYNTHETIC_SENSOR_PATH and
NAVSIM_SYNTHETIC_SCENES_PATH)
"""

import json
import os
import sys
from pathlib import Path

from hydra.utils import instantiate
from omegaconf import OmegaConf

from navsim.common.dataclasses import SensorConfig
from navsim.common.dataloader import SceneLoader

SPLIT_CONFIG = "navsim/planning/script/config/common/train_test_split/scene_filter"


def main(split: str, out_dir: str) -> None:
    root = Path(os.environ["NAVSIM_DEVKIT_ROOT"])
    scene_filter = instantiate(OmegaConf.load(root / SPLIT_CONFIG / "{}.yaml".format(split)))
    loader = SceneLoader(
        data_path=Path(os.environ["NAVSIM_LOG_PATH"]),
        original_sensor_path=Path(os.environ["NAVSIM_SENSOR_PATH"]),
        synthetic_sensor_path=Path(os.environ["NAVSIM_SYNTHETIC_SENSOR_PATH"]),
        synthetic_scenes_path=Path(os.environ["NAVSIM_SYNTHETIC_SCENES_PATH"]),
        scene_filter=scene_filter,
        sensor_config=SensorConfig.build_no_sensors(),
    )
    samples = []
    for stage, tokens in (("one", loader.tokens_stage_one), ("two", loader.reactive_tokens_stage_two)):
        for token in tokens:
            statuses = loader.get_agent_input_from_token(token).ego_statuses
            samples.append(
                {
                    "sample_id": len(samples),
                    "token": token,
                    "stage": stage,
                    "ego_statuses": [
                        {
                            "pose": s.ego_pose.tolist(),
                            "velocity": s.ego_velocity.tolist(),
                            "acceleration": s.ego_acceleration.tolist(),
                            "driving_command": s.driving_command.tolist(),
                        }
                        for s in statuses
                    ],
                }
            )
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "planning_manifest.json"), "w") as handle:
        json.dump({"split": split, "samples": samples}, handle)
    print("wrote {} samples".format(len(samples)))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
