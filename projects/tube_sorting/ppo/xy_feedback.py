"""Signed fine-motion feedback shared by Grid02, R3I and V8. No device I/O."""
import numpy as np


def measured_response(g: dict, command_m: np.ndarray, actual_m: np.ndarray, scale: float,
                      aligned: bool, *, previous_responded: bool = False) -> dict:
    """Measure signed XY travel along the commanded direction."""
    length = float(np.linalg.norm(command_m))
    along = float(actual_m @ (command_m / length))
    threshold = max(g["minimum_response_m"], g["minimum_response_fraction"] * length)
    # Subtracting two metre-scale coordinates can round an exact boundary down.
    responded = along >= threshold - float(np.finfo(float).eps)
    if aligned:
        next_scale = 1.
    elif not responded:
        # The next PPO vector has its own length. Bound the step once it is known.
        next_scale = scale * g["response_scale"]
    elif previous_responded:
        next_scale = max(1., scale / g["response_scale"])
    else:
        # One successful boosted move does not establish response to a smaller step.
        next_scale = scale
    return dict(command_m=length, actual_xy_delta_m=actual_m.tolist(), along_command_m=along,
                threshold_m=threshold, response_fraction=along / length, responded=responded,
                aligned=aligned, scale=scale, next_scale=next_scale)


def fine_response(g: dict, command_m: np.ndarray, actual_m: np.ndarray, scale: float,
                  error_m: np.ndarray, remaining_m: np.ndarray, aligned: bool,
                  *, previous_responded: bool = False) -> dict:
    """Grid02 and R3I also reset gain on a visual target crossing."""
    response = measured_response(g, command_m, actual_m, scale, aligned,
                                 previous_responded=previous_responded)
    response["crossed_target"] = bool(error_m @ remaining_m < 0.)
    if response["crossed_target"]:
        response["next_scale"] = 1.
    return response
