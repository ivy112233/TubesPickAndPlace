"""Box-transfer adapter. Cache columns use the units and order from phase_data.py."""
from joint_goal_act import marker_features
from template_act import TemplateACT

AXES = ("x", "y", "z", "rx", "ry", "rz", "width")
TARGETS = {"X": 0, "Y": 1, "Z": 2, "D": 3}


def build_placement_template(act, spec, config, *, vision=None, residual=None):
    args = dict(axes=AXES, state_dim=config["state_dim"], feature_dim=2,
                horizon=config["num_queries"], features=lambda images: marker_features(images[:, 0]))
    if residual is not None:
        from visual_action import ContinuousResidualACT, VisualResidualACT
        policy = ContinuousResidualACT if residual.get("continuous") else VisualResidualACT
        model = policy(act, spec, vision=vision, residual=residual, **args)
    elif vision is None:
        model = TemplateACT(act, spec, **args)
    else:
        from visual_phase import VisualTemplateACT
        model = VisualTemplateACT(act, spec, vision=vision, **args)
    if set(model.goals) - TARGETS.keys():
        raise ValueError("Unknown placement goal")
    return model
