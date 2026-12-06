from __future__ import annotations

from collections.abc import Iterable, Sequence

import gymnasium as gym
import numpy as np
import torch
from gymnasium import spaces

from env.mujoco_gen.edge_extension_reward import (
    edge_extension_weight,
    nominal_edge_lengths,
    squared_edge_extension,
)

from env.mujoco_gen.topology_envs import (
    _broken_nodes_probability,
    _edge_roles_enabled,
    _edge_direction_enabled,
    control_edge_directions,
    _semantic_edge_roles,
    broken_node_regime_fraction,
    broken_node_regime_slots,
    broken_node_schedule,
    connector_observation_bbox,
    make_truss_env_config,
    resolve_truss_topology,
)


class MjxVectorGraphEnv(gym.Env):
    """Stateful adapter around mujoco-truss-gen's batch-native MJX environment.

    The public API matches the repository's repeated-environment wrapper while
    keeping physics state, observations, and policy actions on the accelerator.
    One instance supports one fixed topology and one fixed batch size.
    """

    accepts_torch_actions = True
    node_action_dim = 1
    node_feature_dim = 6

    def __init__(self, cfg):
        if bool(getattr(cfg, "visualize", False)):
            raise ValueError("The MJX vector backend does not support interactive rendering.")
        eval_backend = str(getattr(cfg, "eval_backend", "mujoco")).lower()
        if bool(getattr(cfg, "save_video", False)) and eval_backend == "mjx":
            raise ValueError(
                "MJX evaluation does not support video capture; use eval_backend=mujoco."
            )

        try:
            import jax
            import jax.numpy as jnp
            from mujoco_truss_gen import MjxNodeVelocityEnv, get_edge_index
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "mujoco_backend=mjx requires mujoco-truss-gen>=0.11.0b0 with "
                "MjxNodeVelocityEnv and a working JAX/MJX installation."
            ) from exc

        self.cfg = cfg
        self._edge_extension_weight = edge_extension_weight(cfg)
        self.task = str(getattr(cfg, "task", "truss-graph"))
        self.topology = resolve_truss_topology(cfg)
        self._broken_node_probability = _broken_nodes_probability(cfg)
        self._broken_nodes_sampling_enabled = True
        self.num_envs = int(getattr(cfg, "num_envs", 1))
        if self.num_envs < 1:
            raise ValueError("num_envs must be at least one.")
        regime_fraction = broken_node_regime_fraction(cfg)
        if (
            broken_node_schedule(cfg) == "interleaved"
            and regime_fraction > 0.0
            and self.num_envs > 1
        ):
            self._broken_regime_slots = broken_node_regime_slots(self.num_envs, regime_fraction)
        else:
            # None (rather than an all-False array) preserves the exact
            # legacy behavior when no regime split is configured -- including
            # the single-env case, which cannot represent both regimes at
            # once and must stay eligible for the plain per-node Bernoulli
            # draw rather than being silently locked to standard.
            self._broken_regime_slots = None

        self._jax = jax
        self._jnp = jnp
        truss_config = make_truss_env_config(cfg)
        if (
            truss_config.domain_randomization is not None
            and truss_config.domain_randomization.model_factory is not None
        ):
            raise ValueError(
                "The MJX vector backend requires fixed-shape domain randomization. "
                "Disable domain_randomization_params.length_scale and "
                "domain_randomization_params.physical_parameters for MJX runs, or use "
                "mujoco_backend=mujoco for model-level randomization."
            )
        mjx_impl = str(getattr(cfg, "mjx_impl", "jax")).lower()
        mjx_env_type = MjxNodeVelocityEnv
        if bool(getattr(cfg, "randomize_start_face", False)):
            from env.mujoco_gen.mjx_face_reset import MjxFaceResetEnv

            mjx_env_type = MjxFaceResetEnv
        if mjx_impl == "warp":
            self._core = mjx_env_type(
                truss_config,
                mjx_impl=mjx_impl,
                warp_graph_mode=str(getattr(cfg, "warp_graph_mode", "warp_staged")).lower(),
                warp_naconmax=self._optional_positive_int(cfg, "warp_naconmax"),
                warp_njmax=self._optional_positive_int(cfg, "warp_njmax"),
            )
        else:
            self._core = mjx_env_type(truss_config, mjx_impl=mjx_impl)
        self.mj_model = self._core.mujoco_model
        connector_bbox = connector_observation_bbox(
            self.mj_model, cfg, truss_config.control_node_observation_source
        )
        if connector_bbox is not None:
            # The MJX core uses this field only to scale observations before JIT compilation.
            self._core._bbox_dimensions = jnp.asarray(
                connector_bbox, dtype=self._core._bbox_dimensions.dtype
            )
        if self._edge_extension_weight:
            bodies, lengths = nominal_edge_lengths(
                self.mj_model, truss_config.control_node_observation_source
            )
            self._edge_extension_bodies = self._jnp.asarray(bodies)
            self._nominal_edge_lengths = self._jnp.asarray(lengths)
        self.max_episode_steps = int(self._core.config.max_steps)
        self.nsubsteps = int(self._core.config.nsubsteps)
        self.speed = float(self._core.config.speed)
        self.graph_node_names = list(self._core._controller.node_names)
        self.passive_node_names = [
            node_name
            for node_name, is_passive in zip(
                self.graph_node_names,
                np.asarray(self._core._controller.passive_node_mask, dtype=bool),
            )
            if is_passive
        ]
        self._base_passive_node_mask = np.asarray(
            self._core._controller.passive_node_mask, dtype=bool
        ).copy()
        if (
            self._broken_node_probability is not None
            and not np.any(~self._base_passive_node_mask)
        ):
            raise ValueError(
                "Broken-node domain randomization requires at least one originally "
                "active control node."
            )
        self._action_mask = torch.as_tensor(~self._base_passive_node_mask)
        self.num_external_actuators = int(len(self.mj_model.external_actuator_ids))

        node_count = int(self._core.action_size)
        if node_count != len(self.graph_node_names):
            raise RuntimeError("MJX control graph action size does not match its node metadata.")
        edge_index = get_edge_index(self.mj_model, graph_view="control")
        self._edge_index = torch.as_tensor(edge_index, dtype=torch.long)
        self._edge_role = None
        self._edge_direction = None
        from env.mujoco_gen.tube_physics import build_tube_physics_metadata, tube_physics_enabled
        self.tube_physics_metadata = {}
        if tube_physics_enabled(cfg):
            from env.mujoco_gen.topology_envs import resolve_truss_realistic
            if resolve_truss_realistic(cfg):
                raise ValueError("Tube physics requires abstract models.")
            self.tube_physics_metadata = {
                k: torch.as_tensor(v) for k, v in build_tube_physics_metadata(
                    self.mj_model, edge_index, _semantic_edge_roles(self.mj_model, graph_view="control"),
                    normalized=bool(self._core.config.normalize_observations)).items()}
        observation_spaces = {
                "x": spaces.Box(
                    low=-np.inf,
                    high=np.inf,
                    shape=(node_count, self.node_feature_dim),
                    dtype=np.float32,
                ),
                "edge_index": spaces.Box(
                    low=0,
                    high=max(node_count - 1, 0),
                    shape=edge_index.shape,
                    dtype=np.int64,
                ),
                "action_mask": spaces.MultiBinary(node_count),
                "rigidity": spaces.Box(
                    low=0.0,
                    high=np.inf,
                    shape=(1,),
                    dtype=np.float32,
                ),
            }
        for key, value in self.tube_physics_metadata.items():
            observation_spaces[key] = spaces.Box(-np.inf, np.inf, shape=tuple(value.shape), dtype=np.float32)
        if _edge_roles_enabled(cfg):
            self._edge_role = torch.as_tensor(
                _semantic_edge_roles(self.mj_model, graph_view="control"),
                dtype=torch.long,
            )
            observation_spaces["edge_role"] = spaces.Box(
                low=0,
                high=1,
                shape=(edge_index.shape[1],),
                dtype=np.int64,
            )
        if _edge_direction_enabled(cfg):
            self._edge_direction = torch.as_tensor(control_edge_directions(self.mj_model))
            observation_spaces["edge_direction"] = spaces.Box(
                low=-1, high=1, shape=(edge_index.shape[1],), dtype=np.float32
            )
        self.observation_space = spaces.Dict(observation_spaces)
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(node_count, self.node_action_dim),
            dtype=np.float32,
        )

        seed = int(getattr(cfg, "seed", 0))
        self._key = jax.random.key(seed)
        self._broken_node_rng = np.random.default_rng(seed)
        self._broken_node_masks = torch.zeros(
            (self.num_envs, node_count),
            dtype=torch.bool,
            device=self.action_device,
        )
        self._state = None
        self.active_env_idx = 0
        self._reset_compiled = jax.jit(self._core.reset)
        self._reset_where_compiled = jax.jit(self._core.reset_where)
        self._step_compiled = jax.jit(self._step_with_reward_adjustments)
        self._step_masked_compiled = jax.jit(self._step_masked)
        self._rigidity_compiled = jax.jit(jax.vmap(self._core._critical_eig))

    @staticmethod
    def _optional_positive_int(cfg, name: str) -> int | None:
        value = getattr(cfg, name, None)
        if value is None:
            return None
        value = int(value)
        if value <= 0:
            raise ValueError(f"{name} must be a positive integer or null.")
        return value

    @property
    def unwrapped(self):
        return self

    @property
    def action_device(self) -> torch.device:
        platform = self._jax.devices()[0].platform
        if platform in {"gpu", "cuda", "rocm"} and torch.cuda.is_available():
            return torch.device("cuda", torch.cuda.current_device())
        return torch.device("cpu")

    def set_active_env(self, env_idx: int) -> None:
        self._validate_index(env_idx)
        self.active_env_idx = int(env_idx)

    def reset(self, task_idx: int | None = None):
        env_idx = self.active_env_idx if task_idx is None else int(task_idx)
        self.set_active_env(env_idx)
        return self.reset_many([env_idx])[0]

    def reset_many(self, env_indices: Iterable[int] | None = None):
        """Reset selected slots in the fixed-size MJX state batch.

        ``None`` resets every environment. On the first call the entire batch
        must be initialized because the JIT-compiled MJX state has a fixed
        leading dimension. Later calls use ``reset_where`` for a subset so
        completed episodes can restart without disturbing environments whose
        episodes are still running. A fresh JAX random key is generated for
        every batch slot, and observations are returned only for the requested
        indices, preserving their input order.
        """
        indices = self._normalize_indices(env_indices)
        keys = self._next_keys()
        if self._state is None:
            flat_obs, self._state = self._reset_compiled(keys)
        elif len(indices) == self.num_envs and indices == list(range(self.num_envs)):
            flat_obs, self._state = self._reset_compiled(keys)
        else:
            mask = self._index_mask(indices)
            flat_obs, self._state = self._reset_where_compiled(keys, self._state, mask)
        self._sample_broken_nodes(indices)
        rigidity = self._rigidity_compiled(self._state.data)
        return self._graph_observations(flat_obs, indices, rigidity)

    def step(self, action):
        result = self.step_many([action], [self.active_env_idx])
        return result[0]

    def step_many(self, actions: Sequence, env_indices: Iterable[int] | None = None):
        if self._state is None:
            raise RuntimeError("reset or reset_many must be called before step_many.")
        indices = self._normalize_indices(env_indices)
        if len(actions) != len(indices):
            raise ValueError(f"Got {len(actions)} actions for {len(indices)} environments.")

        full_actions = torch.zeros(
            (self.num_envs, self._core.action_size),
            dtype=torch.float32,
            device=self.action_device,
        )
        for env_idx, action in zip(indices, actions):
            action_tensor = torch.as_tensor(action, dtype=torch.float32, device=self.action_device)
            expected_shape = tuple(self.action_space.shape)
            if tuple(action_tensor.shape) != expected_shape and action_tensor.numel() != self._core.action_size:
                raise ValueError(
                    f"Action for environment {env_idx} must have shape {expected_shape}; "
                    f"got {tuple(action_tensor.shape)}."
                )
            full_actions[env_idx] = action_tensor.reshape(-1)

        normalized_actions = full_actions.clamp(-1.0, 1.0)
        normalized_actions.masked_fill_(self._broken_node_masks, 0.0)
        physical_actions = normalized_actions * self.speed
        jax_actions = self._jnp.from_dlpack(physical_actions.contiguous())
        keys = self._next_keys()
        mask = self._index_mask(indices)
        if len(indices) == self.num_envs and indices == list(range(self.num_envs)):
            flat_obs, self._state, reward, done, info = self._step_compiled(
                keys, self._state, jax_actions
            )
        else:
            flat_obs, self._state, reward, done, info = self._step_masked_compiled(
                keys, self._state, jax_actions, mask
            )

        observations = self._graph_observations(
            flat_obs, indices, info["critical_eig"]
        )
        rewards = self._to_torch(reward)
        dones = np.asarray(self._jax.device_get(done), dtype=bool)
        torch_info = {key: self._to_torch(value) for key, value in info.items()}
        results = []
        for result_idx, env_idx in enumerate(indices):
            env_info = {key: value[env_idx] for key, value in torch_info.items()}
            env_info["task"] = self.task
            env_info["env_idx"] = env_idx
            if self._broken_regime_slots is not None:
                env_info["regime"] = "broken" if self._broken_regime_slots[env_idx] else "standard"
            env_info["success"] = float(env_info.get("success", 0.0))
            if self._broken_node_probability is not None:
                env_info["broken_node_mask"] = self._broken_node_masks[env_idx].clone()
                env_info["broken_node_count"] = int(
                    self._broken_node_masks[env_idx].sum().item()
                )
            results.append(
                (
                    observations[result_idx],
                    rewards[env_idx],
                    bool(dones[env_idx]),
                    env_info,
                )
            )
        return results

    supports_batched_tensors = True

    @property
    def edge_index(self) -> torch.Tensor:
        return self._edge_index

    @property
    def edge_role(self) -> torch.Tensor | None:
        return self._edge_role

    @property
    def edge_direction(self) -> torch.Tensor | None:
        return self._edge_direction

    def batched_groups(self) -> list[tuple["MjxVectorGraphEnv", torch.Tensor]]:
        """Return ``(env, global_indices)`` pairs for tensor-batched collection."""
        return [(self, torch.arange(self.num_envs, dtype=torch.long))]

    def slot_tasks(self) -> list[str]:
        """Return the replay task key of every batch slot, including broken regimes."""
        from env.mujoco_gen.topology_envs import regime_task_name

        if self._broken_regime_slots is None:
            return [self.task] * self.num_envs
        return [
            regime_task_name(self.task, "broken" if is_broken else "standard")
            for is_broken in self._broken_regime_slots
        ]

    def reset_batch(self, env_indices: Sequence[int] | None = None) -> dict[str, torch.Tensor]:
        """Reset selected slots and return dense observations for the whole batch.

        Rows outside ``env_indices`` are not meaningful after a partial reset;
        callers should merge only the reset rows into their cached observations.
        """
        indices = self._normalize_indices(env_indices)
        keys = self._next_keys()
        if self._state is None or len(indices) == self.num_envs:
            flat_obs, self._state = self._reset_compiled(keys)
        else:
            mask = self._index_mask(indices)
            flat_obs, self._state = self._reset_where_compiled(keys, self._state, mask)
        self._sample_broken_nodes(indices)
        rigidity = self._rigidity_compiled(self._state.data)
        return self._dense_observations(flat_obs, rigidity)

    def step_batch(self, actions: torch.Tensor):
        """Step every slot with a dense ``[num_envs, nodes, 1]`` action tensor.

        Returns ``(observations, reward, done, info)`` where every value is a
        tensor with leading dimension ``num_envs`` and stays on the accelerator.
        """
        if self._state is None:
            raise RuntimeError("reset_batch must be called before step_batch.")
        normalized_actions = (
            actions.to(device=self.action_device, dtype=torch.float32)
            .reshape(self.num_envs, self._core.action_size)
            .clamp(-1.0, 1.0)
            .masked_fill(self._broken_node_masks, 0.0)
        )
        physical_actions = normalized_actions * self.speed
        jax_actions = self._jnp.from_dlpack(physical_actions.contiguous())
        flat_obs, self._state, reward, done, info = self._step_compiled(
            self._next_keys(), self._state, jax_actions
        )
        observations = self._dense_observations(flat_obs, info["critical_eig"])
        torch_info = {key: self._to_torch(value) for key, value in info.items()}
        if self._broken_node_probability is not None:
            torch_info["broken_node_count"] = self._broken_node_masks.sum(dim=-1)
        return (
            observations,
            self._to_torch(reward).float(),
            self._to_torch(done).bool(),
            torch_info,
        )

    def _dense_observations(self, flat_obs, rigidity) -> dict[str, torch.Tensor]:
        obs = self._to_torch(flat_obs)
        node_count = self._core.action_size
        positions = obs[:, : 3 * node_count].reshape(self.num_envs, node_count, 3)
        velocities = obs[:, 3 * node_count : 6 * node_count].reshape(
            self.num_envs, node_count, 3
        )
        device = self._broken_node_masks.device
        return {
            "x": torch.cat((positions, velocities), dim=-1).float(),
            "rigidity": self._to_torch(rigidity).float().reshape(self.num_envs, 1),
            "action_mask": self._action_mask.to(device) & ~self._broken_node_masks,
        }

    def _step_masked(self, keys, state, actions, mask):
        flat_obs, stepped_state, reward, done, info = self._step_with_reward_adjustments(
            keys, state, actions
        )
        # Warp data contains shared, fixed-capacity contact buffers whose leading
        # dimension is not the environment batch. Delegate data merging to the
        # upstream implementation so those leaves remain untouched while the
        # genuinely batched state fields advance only selected environments.
        merged_state = type(state)(
            data=self._core._data_where(mask, state.data, stepped_state.data),
            step_count=self._core._batch_where(
                mask, state.step_count, stepped_state.step_count
            ),
            node_commands=self._core._batch_where(
                mask, state.node_commands, stepped_state.node_commands
            ),
            domain_randomization=self._jax.tree.map(
                lambda old, new: self._core._batch_where(mask, old, new),
                state.domain_randomization,
                stepped_state.domain_randomization,
            ),
        )
        flat_obs = self._core._get_obs(merged_state)
        reward = self._jnp.where(mask, reward, 0.0)
        done = self._jnp.where(mask, done, False)
        info = {key: self._jnp.where(mask, value, 0) for key, value in info.items()}
        return flat_obs, merged_state, reward, done, info

    def _step_with_reward_adjustments(self, keys, state, actions):
        """Use routed actuator energy and add the optional edge extension penalty."""
        flat_obs, stepped_state, reward, done, info = self._core.step(keys, state, actions)
        actuator_commands = stepped_state.data.ctrl[..., self._core._actuator_ids]
        energy_penalty = self._jnp.sum(self._jnp.square(actuator_commands), axis=-1)
        energy_reward = -float(self._core.config.energy_weight) * energy_penalty
        reward = reward - info["energy"] + energy_reward
        info = dict(info)
        info["energy"] = energy_reward
        info["energy_penalty_raw"] = energy_penalty
        if self._edge_extension_weight:
            extension = squared_edge_extension(
                stepped_state.data.xpos, self._edge_extension_bodies,
                self._nominal_edge_lengths, self._jnp,
            )
            penalty = -self._edge_extension_weight * extension
            info["edge_extension_penalty"] = penalty
            reward = reward + penalty
        return flat_obs, stepped_state, reward, done, info

    def _graph_observations(self, flat_obs, indices: Sequence[int], rigidity):
        obs = self._to_torch(flat_obs)
        rigidity = self._to_torch(rigidity)
        node_count = self._core.action_size
        positions = obs[:, : 3 * node_count].reshape(self.num_envs, node_count, 3)
        velocities = obs[:, 3 * node_count : 6 * node_count].reshape(
            self.num_envs, node_count, 3
        )
        features = torch.cat((positions, velocities), dim=-1)
        observations = [
            {
                "x": features[env_idx],
                "edge_index": self._edge_index,
                "action_mask": (
                    self._action_mask.to(self._broken_node_masks.device)
                    & ~self._broken_node_masks[env_idx]
                ).clone(),
                "rigidity": rigidity[env_idx].reshape(1),
            }
            for env_idx in indices
        ]
        if self._edge_role is not None:
            for observation in observations:
                observation["edge_role"] = self._edge_role
        if self._edge_direction is not None:
            for observation in observations:
                observation["edge_direction"] = self._edge_direction
        for observation in observations:
            observation.update(self.tube_physics_metadata)
        return observations

    def _sample_broken_nodes(self, indices: Sequence[int]) -> None:
        if self._broken_node_probability is None:
            self._broken_node_masks[indices] = False
            return

        if not self._broken_nodes_sampling_enabled:
            self._broken_node_masks[indices] = False
            return

        eligible_indices = np.flatnonzero(~self._base_passive_node_mask)
        probability = self._broken_node_probability
        for env_idx in indices:
            if self._broken_regime_slots is not None and not self._broken_regime_slots[env_idx]:
                # This slot is locked to the nominal regime: never sample a
                # broken node here, regardless of the batch-wide toggle,
                # so distillation always has teacher-compatible episodes.
                self._broken_node_masks[env_idx] = False
                continue
            broken = np.zeros_like(self._base_passive_node_mask)
            if probability > 0.0:
                broken[eligible_indices] = (
                    self._broken_node_rng.random(eligible_indices.size) < probability
                )
                if np.all(broken[eligible_indices]):
                    restored_index = int(self._broken_node_rng.choice(eligible_indices))
                    broken[restored_index] = False
            self._broken_node_masks[env_idx] = torch.as_tensor(
                broken, dtype=torch.bool, device=self._broken_node_masks.device
            )

    def set_broken_nodes_sampling_enabled(self, enabled: bool) -> None:
        """Gate future reset-time samples without changing active episode masks."""
        self._broken_nodes_sampling_enabled = bool(enabled)

    def _to_torch(self, value) -> torch.Tensor:
        return torch.utils.dlpack.from_dlpack(value)

    def _next_keys(self):
        keys = self._jax.random.split(self._key, self.num_envs + 1)
        self._key = keys[0]
        return keys[1:]

    def _index_mask(self, indices: Sequence[int]):
        mask = np.zeros(self.num_envs, dtype=bool)
        mask[indices] = True
        return self._jnp.asarray(mask)

    def _normalize_indices(self, env_indices: Iterable[int] | None) -> list[int]:
        if env_indices is None:
            return list(range(self.num_envs))
        indices = [int(index) for index in env_indices]
        if len(set(indices)) != len(indices):
            raise ValueError("Environment indices must be unique.")
        for index in indices:
            self._validate_index(index)
        return indices

    def _validate_index(self, env_idx: int) -> None:
        if env_idx < 0 or env_idx >= self.num_envs:
            raise IndexError(
                f"Environment index {env_idx} is out of range for {self.num_envs} environments."
            )

    def close(self):
        self._state = None

    def render(self, **kwargs):
        raise RuntimeError("The MJX vector backend does not support rendering.")
