"""Shared raw/cropped camera handling for training and checkpoint inference."""

import numpy as np

CAMERAS = ("head_color", "left_wrist_color", "right_wrist_color")


def camera_enabled(policy, camera):
    return bool(policy.get("camera_masks", {}).get(camera, True))


def placeholder(policy):
    return np.zeros(tuple(policy.get("placeholder_shape", [224, 224, 3])), dtype=np.uint8)


def transform_images(images, policy):
    result, masks = {}, {}
    for camera in CAMERAS:
        enabled = camera_enabled(policy, camera)
        masks[camera] = np.bool_(enabled)
        if not enabled:
            result[camera] = placeholder(policy)
            continue
        image = np.asarray(images[camera])
        crop = policy.get("camera_crops", {}).get(camera)
        if crop:
            x, y, width, height = crop["xywh"]
            if list(image.shape) == crop["source_shape"]:
                image = image[y : y + height, x : x + width]
            elif image.shape != (height, width, 3):
                raise ValueError(
                    f"{camera}: expected raw {crop['source_shape']} or cropped {(height, width, 3)}, got {image.shape}; crop before resizing"
                )
        result[camera] = image
    return result, masks
