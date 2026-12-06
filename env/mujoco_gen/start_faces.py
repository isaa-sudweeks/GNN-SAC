from itertools import combinations

import mujoco
import numpy as np
from mujoco_truss_gen import MujocoModel


def _ground_clearance(model, data):
    """Height of the lowest point on a truss contact geom above the ground plane."""
    contacts = (model.geom_bodyid != 0) & (model.geom_conaffinity != 0)
    axes = data.geom_xmat[contacts].reshape(-1, 3, 3)[:, 2, :]
    sizes = model.geom_size[contacts]
    types = model.geom_type[contacts]
    extent = np.empty(len(types))
    spheres = types == mujoco.mjtGeom.mjGEOM_SPHERE
    boxes = types == mujoco.mjtGeom.mjGEOM_BOX
    cylinders = types == mujoco.mjtGeom.mjGEOM_CYLINDER
    if not len(types) or not np.all(spheres | boxes | cylinders):
        raise ValueError("Octahedron face randomization requires sphere, box and cylinder contacts.")
    extent[spheres] = sizes[spheres, 0]
    extent[boxes] = np.sum(np.abs(axes[boxes]) * sizes[boxes], axis=1)
    vertical = np.abs(axes[cylinders, 2])
    extent[cylinders] = (
        sizes[cylinders, 0] * np.sqrt(np.maximum(0.0, 1.0 - vertical**2))
        + sizes[cylinders, 1] * vertical
    )
    return float(np.min(data.geom_xpos[contacts, 2] - extent))


def octahedron_face_poses(
    truss: MujocoModel,
) -> tuple[tuple[tuple[str, ...], ...], np.ndarray]:
    """Precompute one whole-robot reset pose for each labeled support face."""
    model = truss.model
    data = mujoco.MjData(model)
    data.qpos[:] = truss.init_qpos
    mujoco.mj_kinematics(model, data)
    body_ids = np.unique(truss.get_control_node_body_ids("connector_ball"))
    if len(body_ids) != 6:
        raise ValueError("Octahedron face randomization requires six connector balls.")
    names = [model.body(int(body_id)).name.removeprefix("connector_ball_") for body_id in body_ids]
    centers = data.xpos[body_ids].copy()
    center = centers.mean(axis=0)
    clearance = _ground_clearance(model, data)
    translation_ids = truss.pose_position_qpos_indices
    offsets = truss.pose_position_offsets
    positions = truss.init_qpos[translation_ids] + offsets
    free_quat_ids = truss.free_joint_qpos_adrs[:, None] + np.arange(3, 7)
    up = np.array([0.0, 0.0, 1.0])
    faces = []
    poses = []
    for face in combinations(range(len(centers)), 3):
        a, b, c = centers[list(face)]
        normal = np.cross(b - a, c - a)
        normal /= np.linalg.norm(normal)
        heights = (centers - a) @ normal
        if heights.min() < -1e-8 and heights.max() > 1e-8:
            continue
        if normal @ (center - a) < 0:
            normal = -normal
        quat = np.r_[1 + normal @ up, np.cross(normal, up)]
        norm = np.linalg.norm(quat)
        quat = quat / norm if norm > 1e-8 else np.array([0.0, 1.0, 0.0, 0.0])
        matrix = np.empty(9)
        mujoco.mju_quat2Mat(matrix, quat)
        qpos = truss.init_qpos.copy()
        qpos[translation_ids] = (positions - center) @ matrix.reshape(3, 3).T + center - offsets
        for indices in free_quat_ids:
            rotated = np.empty(4)
            mujoco.mju_mulQuat(rotated, quat, qpos[indices])
            qpos[indices] = rotated
        data.qpos[:] = qpos
        mujoco.mj_kinematics(model, data)
        qpos[translation_ids[:, 2]] += clearance - _ground_clearance(model, data)
        faces.append(tuple(names[i] for i in face))
        poses.append(qpos)
    if len(faces) != 8:
        raise ValueError(f"Expected eight octahedron support faces, found {len(faces)}.")
    return tuple(faces), np.stack(poses)
