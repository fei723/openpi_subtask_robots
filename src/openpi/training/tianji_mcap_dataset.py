"""OpenPI samples built directly from native MCAP at this model's frequency."""

import numpy as np

from openpi.shared.tianji_mcap import ARM_COMMAND
from openpi.shared.tianji_mcap import COMMAND_TOPICS
from openpi.shared.tianji_mcap import HEAD
from openpi.shared.tianji_mcap import RGB_TOPICS
from openpi.shared.tianji_mcap import STATE_TOPICS
from openpi.shared.tianji_mcap import McapEpisode
from openpi.shared.tianji_mcap import load_manifest


class TianjiMcapDataset:
    def __init__(self, manifest_path, action_horizon, *, fps=30, rgb_views=("head",)):
        if action_horizon < 1 or fps <= 0:
            raise ValueError("Expected a positive horizon and sampling frequency.")
        self.horizon = action_horizon
        self.rgb_views = tuple(rgb_views)
        self.episodes, self.samples = [], []
        for entry in load_manifest(manifest_path, "train"):
            reader = McapEpisode(entry["path"], rgb_views=self.rgb_views)
            start, end = reader.bounds((HEAD, ARM_COMMAND, *STATE_TOPICS, *COMMAND_TOPICS))
            times = start + np.rint(np.arange(int((end - start) * fps / 1e9) + 1) * 1e9 / fps).astype(np.int64)
            states, actions = np.zeros((2, len(times), 62), dtype=np.float32)
            observations_valid = np.ones(len(times), dtype=bool)
            targets_valid = np.ones(len(times), dtype=bool)
            for i, time_ns in enumerate(times):
                try:
                    states[i] = reader.vector(time_ns)
                    for view in self.rgb_views:
                        reader.at(RGB_TOPICS[view], time_ns, max_age_ns=100_000_000)
                except ValueError:
                    observations_valid[i] = False
                try:
                    actions[i] = reader.vector(time_ns, command=True)
                except ValueError:
                    targets_valid[i] = False
            episode_index = len(self.episodes)
            self.episodes.append((reader, entry["task"], times, states, actions))
            for i in range(len(times) - self.horizon + 1):
                if observations_valid[i] and targets_valid[i : i + self.horizon].all():
                    self.samples.append((episode_index, i))
        if not self.samples:
            raise ValueError("No complete OpenPI windows. Check episode duration and source-time gaps.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        episode_index, i = self.samples[index]
        reader, task, times, states, actions = self.episodes[episode_index]
        sample = {
            "observation/state": states[i].copy(),
            "actions": actions[i : i + self.horizon].copy(),
            "prompt": task,
        }
        for view in self.rgb_views:
            key = "observation/image" if view == "head" else f"observation/{view}_image"
            sample[key] = reader.rgb(view, times[i])
        return sample
