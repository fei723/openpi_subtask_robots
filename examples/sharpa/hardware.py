"""Hardware boundary for the Sharpa real-robot client.

The hardware integrator should implement :func:`create_hardware` and a
concrete :class:`Hardware` subclass in this file.  OpenPI-specific concerns
such as WebSocket transport, the 32D policy layout, and Rot6D conversion live
in ``real_client.py`` and must not be duplicated here.
"""

from __future__ import annotations

import abc
import dataclasses
import pathlib

import numpy as np


@dataclasses.dataclass(frozen=True)
class HardwareObservation:
    """One synchronized observation from the robot.

    Conventions:
        ee_position: Shape ``(3,)`` in meters, expressed in the same robot
            base frame used to collect the training dataset.
        ee_rotation_matrix: Shape ``(3, 3)`` representing ``R_base_ee``.
        hand_joint_positions: Shape ``(22,)`` in exactly the same units and
            joint order as the LeRobot dataset.  This boundary does not guess
            or convert units; the hardware integrator must confirm them from
            the data-collection and controller code.
        head_image: HWC RGB ``uint8`` image from the head camera.
        right_hand_image: HWC RGB ``uint8`` image from the right-hand camera.
        skill_active: Current discrete skill state.  The current basic-task
            deployment must return ``0.0`` because no atomic skill is wired.
    """

    ee_position: np.ndarray
    ee_rotation_matrix: np.ndarray
    hand_joint_positions: np.ndarray
    head_image: np.ndarray
    right_hand_image: np.ndarray
    skill_active: float = 0.0


class Hardware(abc.ABC):
    """ECO65 arm, Sharpa hand, and camera interface used by the Client.

    A concrete implementation owns all device-specific dependencies, IK (if
    the arm controller does not accept Cartesian targets), calibrated limits,
    collision checks, interpolation, watchdogs, and emergency-stop behavior.
    Construction and observation-only use must not enable motion.  Before the
    first command, the implementation must arm a low-level watchdog that stays
    effective if this Python process, the network, or the inference Server hangs.
    """

    @abc.abstractmethod
    def read_observation(self) -> HardwareObservation:
        """Return a time-aligned robot-and-camera observation."""

    @abc.abstractmethod
    def command_targets(
        self,
        ee_position: np.ndarray,
        ee_rotation_matrix: np.ndarray,
        hand_joint_positions: np.ndarray,
    ) -> None:
        """Command absolute EE pose and absolute 22D hand-joint targets.

        Validate workspace/joint/velocity limits in the hardware safety stack;
        never assume that policy-side validation is a physical safety check.
        """

    @abc.abstractmethod
    def reset(self) -> None:
        """Move to the deployment reset pose using the hardware safety stack."""

    @abc.abstractmethod
    def hold(self) -> None:
        """Safely hold the current robot pose after normal termination."""

    @abc.abstractmethod
    def emergency_stop(self) -> None:
        """Stop motion after an inference, validation, or command failure."""

    @abc.abstractmethod
    def close(self) -> None:
        """Release robot, hand, and camera resources."""


def create_hardware(config_path: pathlib.Path | None) -> Hardware:
    """Construct the site-specific hardware implementation.

    This is the only factory that the hardware integrator must replace.  Keep
    its signature stable so ``real_client.py`` never needs device-specific
    imports or command-line flags.  ``config_path`` may point to a YAML/JSON
    file interpreted entirely by the implementation.
    """

    raise NotImplementedError(
        "Implement create_hardware() in examples/sharpa/hardware.py using the "
        "ECO65 arm, Sharpa hand, and two camera interfaces."
    )
