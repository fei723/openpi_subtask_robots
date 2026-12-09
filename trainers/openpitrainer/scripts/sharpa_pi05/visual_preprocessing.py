"""Shared raw/cropped camera handling for training and checkpoint inference."""

import numpy as np

CAMERAS = ("head_color", "left_wrist_color", "right_wrist_color")


def camera_enabled(policy, camera):
    return bool(policy.get("camera_masks", {}).get(camera, True))


def placeholder(policy):
    return np.zeros(tuple(policy.get("placeholder_shape", [224, 224, 3])), dtype=np.uint8)


def raw_cameras(policy):
    """Physical sources needed to construct every enabled model image."""
    sources = policy.get("camera_sources", {})
    return tuple(
        dict.fromkeys(
            sources.get(camera, camera) for camera in CAMERAS if camera_enabled(policy, camera)
        )
    )


def transform_images(images, policy):
    result, masks = {}, {}
    for camera in CAMERAS:
        enabled = camera_enabled(policy, camera)
        masks[camera] = np.bool_(enabled)
        if not enabled:
            result[camera] = placeholder(policy)
            continue
        crop = policy.get("camera_crops", {}).get(camera)
        source = policy.get("camera_sources", {}).get(camera, camera)
        image = images.get(camera) if source != camera else images[camera]
        if source != camera and crop:
            source_image = np.asarray(images[source])
            if list(source_image.shape) != crop["source_shape"]:
                raise ValueError(
                    f"{source}: expected full raw {crop['source_shape']}; crop before resizing"
                )
        # Training decodes the materialized crop. Raw inference can omit this
        # destination slot and derive it from the physical source camera.
        materialized = (
            crop and image is not None and np.shape(image) == (crop["xywh"][3], crop["xywh"][2], 3)
        )
        if source != camera and not materialized:
            image = images[source]
        image = np.asarray(image)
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
