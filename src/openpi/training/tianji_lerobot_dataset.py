"""OpenPI's LeRobot v3 windows, with measured state and pre-controller teleop labels."""

import numpy as np

from openpi.shared.tianji_lerobot import ACTION_KEYS
from openpi.shared.tianji_lerobot import RGB_KEYS
from openpi.shared.tianji_lerobot import STATE_KEYS
from openpi.shared.tianji_lerobot import load_episodes
from openpi.shared.tianji_lerobot import valid_windows


class TianjiLeRobotDataset:
    def __init__(
        self, collection, action_horizon, *, rgb_views=("head", "left_wrist", "right_wrist"), decode_images=True
    ):
        self.episodes = load_episodes(collection)
        self.horizon, self.rgb_views, self.decode_images = action_horizon, tuple(rgb_views), decode_images
        self.samples = []
        for index, episode in enumerate(self.episodes):
            observation = episode.valid((*STATE_KEYS, *(RGB_KEYS[v] for v in self.rgb_views)))
            anchors = valid_windows(episode.valid(ACTION_KEYS), self.horizon)
            self.samples.extend((index, int(i)) for i in anchors[observation[anchors]])
        if not self.samples:
            raise ValueError("No valid LeRobot action windows after episode/temporal filtering")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        ep, start = self.samples[index]
        episode = self.episodes[ep]
        item = {
            "observation/state": episode.states[start].copy(),
            "actions": episode.actions[start : start + self.horizon].copy(),
            "prompt": episode.task,
        }
        for view in self.rgb_views:
            key = "observation/image" if view == "head" else f"observation/{view}_image"
            item[key] = episode.rgb(view, start) if self.decode_images else np.zeros((32, 32, 3), dtype=np.uint8)
        return item
