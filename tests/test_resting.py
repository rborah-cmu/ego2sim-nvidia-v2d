import numpy as np
from scipy.spatial.transform import Rotation as Rot

from e2s.geometry import resting, runs, turning_still


def poses(angles_deg, jitter_m=0.0, seed=0):
    rng = np.random.default_rng(seed)
    W = np.tile(np.eye(4), (len(angles_deg), 1, 1))
    W[:, :3, :3] = Rot.from_euler("z", angles_deg, degrees=True).as_matrix()
    W[:, :3, 3] = rng.normal(0, jitter_m, (len(angles_deg), 3))
    return W


def test_leaning_hand_keeps_rest_and_handling_ends_it():
    ang = np.r_[np.zeros(40), np.linspace(0, 90, 20), np.full(40, 90.0)]   # rests, is turned, rests again
    W = poses(ang, jitter_m=0.02)                                           # centimetre camera jitter
    contact = np.ones(len(ang), bool)                                       # a hand touches it all the time
    st = runs(resting(contact, W), 8)
    assert len(st) == 2 and st[0][1] <= 42 and st[1][0] >= 57


def test_untracked_frames_are_not_still():
    W = poses(np.zeros(30))
    W[10:15] = np.nan
    assert not turning_still(W)[10:20].any() and turning_still(W)[25 - 5]
