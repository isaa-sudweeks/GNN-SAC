import jax
import jax.numpy as jnp
from mujoco import mjx
from mujoco_truss_gen import MjxNodeVelocityEnv

from env.mujoco_gen.start_faces import octahedron_face_poses


class MjxFaceResetEnv(MjxNodeVelocityEnv):
    """Use a random nominal face pose when resetting each MJX world."""

    def __init__(self, config, **kwargs):
        super().__init__(config, **kwargs)
        _, poses = octahedron_face_poses(self.mujoco_model)
        self._face_qpos = jnp.asarray(poses, dtype=self._data_template.qpos.dtype)

    def _reset_one(self, key, domain_randomization):
        # Follow the 0.12.5 reset sequence with a different nominal qpos per world.
        qpos_key, qvel_key, face_key = jax.random.split(key, 3)
        face = jax.random.randint(face_key, (), 0, len(self._face_qpos))
        qpos = self._face_qpos[face] + jax.random.uniform(
            qpos_key, self._data_template.qpos.shape, minval=-0.005, maxval=0.005
        )
        qvel = self._data_template.qvel + jax.random.uniform(
            qvel_key, self._data_template.qvel.shape, minval=-0.005, maxval=0.005
        )
        data = self._data_template.replace(
            qpos=self._apply_initial_pose(qpos, domain_randomization),
            qvel=qvel,
            ctrl=jnp.zeros_like(self._data_template.ctrl),
        )
        model = self._model_for_domain(domain_randomization)
        data = mjx.forward(model, data)
        data = self._lift_above_terrain(model, data)
        data = self._angle_bisector_controller.initialize(data)
        if self._reset_act_adrs.size:
            act = data.act.at[self._reset_act_adrs].set(data.ten_length[self._reset_tendon_ids])
            data = data.replace(act=act)
        return mjx.forward(model, data)
