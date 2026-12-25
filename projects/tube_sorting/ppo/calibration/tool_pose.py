"""An orientation choice in the calibrated, open-lid setup. No simulation state."""
import numpy as np
from scipy.spatial.transform import Rotation


def yaw_for(pair):
    """Turn the housing away from the rear lid for both ends of a transfer.

    Based on a CAD sweep at 0 and -90 degrees for the interior slots.
    A source or destination in the first two interior rows, or in the
    right portion of red row D, can put the housing within 2 mm of a lid.
    """
    for name in pair:
        rack,row=name[:2]
        if row in "BC" or (rack=="B" and row=="D" and int(name[2:])>=5):
            return -90
    return 0


def pose_at(xy, tip, u, yaw_deg, *, placement=False, seat_bias_mm=0.):
    """Pick residuals follow the jaws. Insertion corrections are in station axes.

    The lateral arm deflection in transit is in station coordinates even
    when the wrist turns. Rotating its correction with the jaw displaces
    the shaft across the adjacent wall on insertion.
    """
    x,y,z,rx,ry=u[:5]
    yaw=Rotation.from_euler("z",yaw_deg,degrees=True).as_matrix()
    z=z+seat_bias_mm*np.clip((36.-z)/30.,0.,1.)
    pose=np.eye(4)
    delta=Rotation.from_rotvec([rx*.001,ry*.001,0.]).as_matrix()
    pose[:3,:3]=(delta@yaw if placement else yaw@delta)@np.diag([1.,-1.,-1.])
    residual=np.array([x,y]) if placement else yaw[:2,:2]@[x,y]
    pinch=np.r_[np.asarray(xy)+residual,882.+z]*.001
    pose[:3,3]=pinch-pose[:3,:3]@tip
    return pose
