from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
SAC_ROOT = ROOT / "sac"
for path in (ROOT, SAC_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from torch_geometric.data import Data
from mujoco_truss_gen import (
    DomainRandomizationConfig,
    PRESETS,
    MujocoModel,
    TrussPhysicalParameters,
    get_node_features,
)

from common.gnn_buffer import GNNBuffer
from common.parser import parse_cfg
from env import make_env
from env.mujoco_gen.topology_envs import (
    MujocoPresetGraphEnv,
    _RUNTIME_DOMAIN_RANDOMIZATION_FIELDS,
    _broken_nodes_probability,
    _domain_randomization,
    make_truss_env_config,
    _physical_parameters_from_config,
    _randomized_physical_parameter_overrides,
)
from gnn_sac import GNNSAC
from padded_mlp_sac import PaddedMLPSAC
from sim_to_real_io import load_triangle_graph_definition
from trainer.online_trainer import OnlineTrainer


def flat_test_cfg(**overrides):
    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "config" / "algorithm.yaml"),
        OmegaConf.load(ROOT / "config" / "environment.yaml"),
        OmegaConf.create(
            {
                "save_video": False,
                "multitask": False,
                "device": "cpu",
                "steps": 20,
                "seed_steps": 1,
                "batch_size": 2,
                "enable_wandb": False,
                "save_csv": False,
                "save_agent": False,
                "target_entropy": "auto",
                "work_dir": str(ROOT / "logs" / "test-smoke"),
            }
        ),
    )
    cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return parse_cfg(cfg)


def graph_test_cfg(**overrides):
    cfg = OmegaConf.merge(
        OmegaConf.load(ROOT / "config" / "algorithm.yaml"),
        OmegaConf.load(ROOT / "config" / "environment.yaml"),
        OmegaConf.load(ROOT / "config" / "sac_backend" / "gnn.yaml"),
        OmegaConf.create(
            {
                "save_video": False,
                "multitask": False,
                "device": "cpu",
                "steps": 20,
                "seed_steps": 1,
                "batch_size": 2,
                "enable_wandb": False,
                "save_csv": False,
                "save_agent": False,
                "target_entropy": "auto",
                "work_dir": str(ROOT / "logs" / "test-smoke"),
            }
        ),
    )
    cfg = OmegaConf.merge(cfg, OmegaConf.create(overrides))
    return parse_cfg(cfg)


class GNNMujocoTrussGenSmokeTest(unittest.TestCase):
    def test_hardware_octahedron_compiles_with_measured_geometry_and_routing(self):
        config_dir = ROOT / "config"
        hardware = load_triangle_graph_definition(config_dir / "tracker_maps" / "robot_def.json")
        with initialize_config_dir(config_dir=str(config_dir), version_base=None):
            training = compose(config_name="config", overrides=["+experiment=sim_to_real_hardware"])
            inference = compose(config_name="inference/gnn_hardware_octahedron")

        training_env_config = make_truss_env_config(training)
        inference_env_config = make_truss_env_config(inference)
        self.assertIsNone(training_env_config.domain_randomization.model_factory)
        for config in (training_env_config, inference_env_config):
            model = MujocoModel(config.model_source)
            graph = model.control_graph
            self.assertEqual(tuple(graph.control_node_names), hardware.control_node_names)
            self.assertEqual(tuple(graph.passive_control_node_names), hardware.passive_control_node_names)
            self.assertEqual(
                tuple((edge.from_node, edge.to_node) for edge in graph.actuator_edges),
                hardware.actuator_edges,
            )
            self.assertEqual(len(model.external_actuator_ids), 8)
            positions = model.get_control_node_position_dict("connector_ball")
            lengths = [np.linalg.norm(positions[a] - positions[b])
                       for a, b, kind in hardware.edges if kind == "tube"]
            self.assertEqual(len(lengths), 12)
            np.testing.assert_allclose(lengths, 627.5 / 9 * 0.0254, atol=2e-4)
            for name in hardware.control_node_names:
                expected_mass = 1.0 if name in hardware.passive_control_node_names else 1.98
                self.assertAlmostEqual(model.model.body_mass[model.node_body_ids[name]], expected_mass)

        env = MujocoPresetGraphEnv(inference)
        try:
            faces = set()
            body_ids = np.unique(env.mj_model.get_control_node_body_ids("connector_ball"))
            for seed in range(48):
                _, info = env.reset(seed=seed)
                face = info["domain_randomization"]["initial_support_face"]
                lowest = body_ids[np.argsort(env.mj_model.data.xpos[body_ids, 2])[:3]]
                self.assertEqual(set(face), {
                    env.mj_model.model.body(int(body)).name.removeprefix("connector_ball_")
                    for body in lowest
                })
                faces.add(face)
            self.assertEqual(len(faces), 8)
            observation, _ = env.reset(seed=1)
            self.assertEqual(int(np.count_nonzero(observation["action_mask"])), 8)
            zero_command = np.zeros(env.action_space.shape)
            for _ in range(30):
                observation, _, terminated, truncated, _ = env.step(zero_command)
                self.assertFalse(terminated or truncated)
                self.assertTrue(np.isfinite(observation["x"]).all())
            velocities = env.mj_model.get_control_node_velocity_linear_dict("connector_ball")
            self.assertLess(np.linalg.norm(list(velocities.values()), axis=1).max(), 0.01)
        finally:
            env.close()

    def test_broken_nodes_configuration_validation_and_master_gating(self):
        enabled = {
            "enabled": True,
            "probability": 0.25,
        }
        valid = graph_test_cfg(
            domain_randomization=True,
            graph_features={"node_roles": True},
            use_control_graph=True,
            domain_randomization_params={"broken_nodes": enabled},
        )
        self.assertEqual(_broken_nodes_probability(valid), 0.25)

        for probability in (-0.01, 1.01, float("nan"), float("inf"), "invalid"):
            invalid = OmegaConf.merge(
                valid,
                {"domain_randomization_params": {"broken_nodes": {
                    "enabled": True,
                    "probability": probability,
                }}},
            )
            with self.subTest(probability=probability):
                with self.assertRaisesRegex(ValueError, "within \\[0, 1\\]"):
                    _broken_nodes_probability(invalid)

        without_roles = OmegaConf.merge(valid, {"graph_features": {"node_roles": False}})
        with self.assertRaisesRegex(ValueError, "graph_features.node_roles=true"):
            _broken_nodes_probability(without_roles)

        without_control_graph = OmegaConf.merge(valid, {"use_control_graph": False})
        with self.assertRaisesRegex(ValueError, "use_control_graph=true"):
            _broken_nodes_probability(without_control_graph)

        master_disabled = OmegaConf.merge(
            without_roles,
            {
                "domain_randomization": False,
                "domain_randomization_params": {
                    "broken_nodes": {"enabled": True, "probability": 2.0}
                },
            },
        )
        self.assertIsNone(_broken_nodes_probability(master_disabled))

        yaml_cfg = OmegaConf.load(ROOT / "config" / "physics" / "domain_randomization.yaml")
        self.assertFalse(yaml_cfg.domain_randomization_params.broken_nodes.enabled)
        self.assertEqual(yaml_cfg.domain_randomization_params.broken_nodes.probability, 0.1)

    def test_fixed_topology_mjx_training_uses_distinct_native_eval_env(self):
        cfg = SimpleNamespace(
            task="truss-graph",
            env_name="truss-graph",
            mujoco_backend="mjx",
            eval_backend="mujoco",
            num_envs=1024,
            domain_randomization=False,
            eval_task=None,
            resume_from_checkpoint=None,
            work_dir=str(ROOT / "logs" / "test-smoke"),
        )
        training_env = SimpleNamespace()
        native_eval_env = SimpleNamespace()
        agent = SimpleNamespace(model="dummy")

        with patch("env.make_env", return_value=native_eval_env) as make_eval_env:
            trainer = OnlineTrainer(
                cfg=cfg,
                env=training_env,
                agent=agent,
                buffer=None,
                logger=SimpleNamespace(),
            )

        eval_cfg = make_eval_env.call_args.args[0]
        self.assertIs(trainer.eval_env, native_eval_env)
        self.assertEqual(eval_cfg.mujoco_backend, "mujoco")
        self.assertEqual(eval_cfg.num_envs, 1)
        self.assertEqual(cfg.mujoco_backend, "mjx")

    def test_mjx_training_uses_native_mujoco_for_topology_evaluation(self):
        class DummyTrainingBuckets:
            is_topology_bucket = True
            topologies = ["octahedron", "tetrahedron"]
            topology_representative_indices = {"octahedron": 0, "tetrahedron": 1}

        class DummyNativeEvalEnv:
            num_envs = 2

            def __init__(self):
                self.active_env_idx = 0
                self.reset_task_indices = []
                self.selected_env_indices = []

            def set_active_env(self, env_idx):
                self.selected_env_indices.append(env_idx)

            def reset(self, task_idx=None):
                self.active_env_idx = int(task_idx or 0)
                self.reset_task_indices.append(task_idx)
                return torch.tensor([float(self.active_env_idx)])

            def step(self, action):
                reward = torch.tensor(float(self.active_env_idx + 1))
                info = {
                    "success": torch.tensor(float(self.active_env_idx)),
                    "com_delta_x": torch.tensor(0.25 * float(self.active_env_idx + 1)),
                    "terminated": torch.tensor(0.0),
                    "truncated": torch.tensor(1.0),
                }
                return torch.tensor([float(self.active_env_idx)]), reward, True, info

            def close(self):
                return

        class DummyAgent:
            model = "dummy"

            def act(self, obs, t0=False, eval_mode=False):
                return torch.tensor([0.0])

        class DummyLogger:
            video = None

        cfg = SimpleNamespace(
            task="truss-graph",
            env_name="truss-graph",
            mujoco_backend="mjx",
            eval_backend="mujoco",
            domain_randomization=False,
            eval_task=None,
            eval_episodes=1,
            save_video=False,
            multitask=False,
            truss_topologies=["octahedron", "tetrahedron"],
            tasks=["truss-graph:octahedron", "truss-graph:tetrahedron"],
            resume_from_checkpoint=None,
            work_dir=str(ROOT / "logs" / "test-smoke"),
        )
        eval_env = DummyNativeEvalEnv()
        captured_cfg = None

        def make_eval_env(eval_cfg):
            nonlocal captured_cfg
            captured_cfg = eval_cfg
            return eval_env

        with patch("env.make_env", side_effect=make_eval_env):
            trainer = OnlineTrainer(
                cfg=cfg,
                env=DummyTrainingBuckets(),
                agent=DummyAgent(),
                buffer=None,
                logger=DummyLogger(),
            )

        self.assertEqual(captured_cfg.mujoco_backend, "mujoco")
        self.assertTrue(captured_cfg.multitask)
        self.assertEqual(captured_cfg.num_envs, 1)
        self.assertEqual(
            list(captured_cfg.tasks),
            ["truss-graph:octahedron", "truss-graph:tetrahedron"],
        )

        metrics = trainer.eval()

        self.assertEqual(eval_env.reset_task_indices, [0, 1])
        self.assertEqual(metrics["octahedron_episode_reward"], 1.0)
        self.assertEqual(metrics["tetrahedron_episode_reward"], 2.0)
        self.assertEqual(metrics["episode_reward"], 1.5)
        self.assertEqual(metrics["octahedron_episode_distance"], 0.25)
        self.assertEqual(metrics["tetrahedron_episode_distance"], 0.5)
        self.assertEqual(metrics["episode_distance"], 0.375)

        trainer._activate_shared_eval_env(1724)
        self.assertEqual(eval_env.selected_env_indices, [])

    def test_extra_eval_topologies_are_held_out_from_training_aggregate(self):
        class DummyTrainingBuckets:
            is_topology_bucket = True
            topologies = ["octahedron", "tetrahedron"]
            topology_representative_indices = {"octahedron": 0, "tetrahedron": 1}

        class DummyNativeEvalEnv:
            num_envs = 3

            def __init__(self):
                self.active_env_idx = 0

            def reset(self, task_idx=None):
                self.active_env_idx = int(task_idx or 0)
                return torch.tensor([float(self.active_env_idx)])

            def step(self, action):
                value = float(self.active_env_idx + 1)
                info = {
                    "success": torch.tensor(value),
                    "truncated": torch.tensor(1.0),
                    "com_delta_x": torch.tensor(value / 4),
                }
                return torch.tensor([value]), torch.tensor(value), True, info

            def close(self):
                return

        class DummyAgent:
            model = "dummy"

            def act(self, obs, t0=False, eval_mode=False):
                return torch.tensor([0.0])

        cfg = SimpleNamespace(
            task="truss-graph",
            env_name="truss-graph",
            mujoco_backend="mjx",
            eval_backend="mujoco",
            domain_randomization=False,
            eval_task=None,
            eval_extra_topologies=[
                "tetrahedron",
                "henneberg_n6_1tube_2",
                "henneberg_n6_1tube_2",
            ],
            eval_episodes=1,
            save_video=False,
            multitask=False,
            truss_topologies=["octahedron", "tetrahedron"],
            tasks=["truss-graph:octahedron", "truss-graph:tetrahedron"],
            resume_from_checkpoint=None,
            work_dir=str(ROOT / "logs" / "test-smoke"),
        )
        captured_cfg = None

        def make_eval_env(eval_cfg):
            nonlocal captured_cfg
            captured_cfg = eval_cfg
            return DummyNativeEvalEnv()

        with patch("env.make_env", side_effect=make_eval_env):
            trainer = OnlineTrainer(
                cfg=cfg,
                env=DummyTrainingBuckets(),
                agent=DummyAgent(),
                buffer=None,
                logger=SimpleNamespace(video=None),
            )

        self.assertEqual(
            list(captured_cfg.truss_topologies),
            ["octahedron", "tetrahedron", "henneberg_n6_1tube_2"],
        )
        self.assertEqual(
            list(captured_cfg.tasks),
            [
                "truss-graph:octahedron",
                "truss-graph:tetrahedron",
                "truss-graph:henneberg_n6_1tube_2",
            ],
        )

        metrics = trainer.eval()

        self.assertEqual(metrics["episode_reward"], 1.5)
        self.assertEqual(metrics["episode_distance"], 0.375)
        self.assertEqual(metrics["heldout_episode_reward"], 3.0)
        self.assertEqual(metrics["heldout_episode_distance"], 0.75)
        self.assertEqual(metrics["all_episode_reward"], 2.0)
        self.assertEqual(metrics["all_episode_distance"], 0.5)
        self.assertEqual(metrics["henneberg_n6_1tube_2_episode_reward"], 3.0)

    def test_extra_eval_topologies_require_native_mujoco_backend(self):
        cfg = SimpleNamespace(
            task="truss-graph",
            mujoco_backend="mjx",
            eval_backend="mjx",
            domain_randomization=False,
            eval_task=None,
            eval_extra_topologies=["tetrahedron"],
            truss_topologies=None,
            truss_topology="octahedron",
            resume_from_checkpoint=None,
            work_dir=str(ROOT / "logs" / "test-smoke"),
        )

        with self.assertRaisesRegex(ValueError, "requires eval_backend=mujoco"):
            OnlineTrainer(
                cfg=cfg,
                env=SimpleNamespace(),
                agent=SimpleNamespace(model="dummy"),
                buffer=None,
                logger=SimpleNamespace(),
            )

    def test_single_training_topology_is_included_with_extra_eval_topologies(self):
        cfg = SimpleNamespace(
            task="truss-graph",
            env_name="truss-graph",
            mujoco_backend="mujoco",
            eval_backend="mujoco",
            domain_randomization=False,
            eval_task=None,
            eval_extra_topologies=["tetrahedron"],
            truss_topologies=None,
            truss_topology="octahedron",
            resume_from_checkpoint=None,
            work_dir=str(ROOT / "logs" / "test-smoke"),
        )
        captured_cfg = None

        def make_eval_env(eval_cfg):
            nonlocal captured_cfg
            captured_cfg = eval_cfg
            return SimpleNamespace()

        with patch("env.make_env", side_effect=make_eval_env):
            trainer = OnlineTrainer(
                cfg=cfg,
                env=SimpleNamespace(),
                agent=SimpleNamespace(model="dummy"),
                buffer=None,
                logger=SimpleNamespace(),
            )

        self.assertEqual(
            list(captured_cfg.truss_topologies),
            ["octahedron", "tetrahedron"],
        )
        self.assertEqual(trainer._eval_training_topologies, ["octahedron"])
        self.assertEqual(trainer._eval_heldout_topologies, ["tetrahedron"])

    def test_eval_scalar_value_moves_tensor_to_host_scalar(self):
        self.assertEqual(OnlineTrainer._scalar_value(torch.tensor(2.5)), 2.5)
        self.assertEqual(OnlineTrainer._scalar_value(3), 3.0)
        with self.assertRaisesRegex(ValueError, "Expected a scalar tensor"):
            OnlineTrainer._scalar_value(torch.tensor([1.0, 2.0]))

    def test_shared_single_environment_evaluation_does_not_select_a_slot(self):
        class SingleEnvironmentWrapper:
            num_envs = 1

            def set_active_env(self, env_idx):
                raise AttributeError("Wrapped environment does not support multiple active envs")

        trainer = OnlineTrainer.__new__(OnlineTrainer)
        trainer.env = SingleEnvironmentWrapper()
        trainer.eval_env = trainer.env

        trainer._activate_shared_eval_env(0)

    def test_shared_vector_environment_evaluation_selects_requested_slot(self):
        class VectorEnvironmentWrapper:
            num_envs = 2

            def __init__(self):
                self.selected_env_indices = []

            def set_active_env(self, env_idx):
                self.selected_env_indices.append(env_idx)

        trainer = OnlineTrainer.__new__(OnlineTrainer)
        trainer.env = VectorEnvironmentWrapper()
        trainer.eval_env = trainer.env

        trainer._activate_shared_eval_env(1)

        self.assertEqual(trainer.env.selected_env_indices, [1])

    def test_action_noise_is_domain_randomization_gated(self):
        trainer = OnlineTrainer.__new__(OnlineTrainer)
        action = torch.zeros(8)

        trainer.cfg = SimpleNamespace(
            domain_randomization=False,
            domain_randomization_params={
                "action_noise": {
                    "enabled": True,
                    "std": 10.0,
                    "clip_low": -0.1,
                    "clip_high": 0.1,
                    "apply_to_seed_actions": True,
                }
            },
        )
        self.assertTrue(torch.equal(trainer._apply_action_noise(action), action))

        trainer.cfg.domain_randomization = True
        torch.manual_seed(1)
        noisy_action = trainer._apply_action_noise(action)
        self.assertFalse(torch.equal(noisy_action, action))
        self.assertTrue(torch.all(noisy_action <= 0.1))
        self.assertTrue(torch.all(noisy_action >= -0.1))

        trainer.cfg.domain_randomization_params["action_noise"]["apply_to_seed_actions"] = False
        self.assertTrue(torch.equal(trainer._apply_action_noise(action, seed_action=True), action))

    def test_observation_noise_is_domain_randomization_gated(self):
        trainer = OnlineTrainer.__new__(OnlineTrainer)
        obs = torch.zeros(8)

        trainer.cfg = SimpleNamespace(
            domain_randomization=False,
            domain_randomization_params={
                "observation_noise": {
                    "enabled": True,
                    "std": 10.0,
                    "clip_low": -0.1,
                    "clip_high": 0.1,
                }
            },
        )
        self.assertTrue(torch.equal(trainer._apply_observation_noise(obs), obs))

        trainer.cfg.domain_randomization = True
        torch.manual_seed(1)
        noisy_obs = trainer._apply_observation_noise(obs)
        self.assertFalse(torch.equal(noisy_obs, obs))
        self.assertTrue(torch.all(noisy_obs <= 0.1))
        self.assertTrue(torch.all(noisy_obs >= -0.1))

    def test_observation_noise_only_changes_graph_node_features(self):
        trainer = OnlineTrainer.__new__(OnlineTrainer)
        trainer.cfg = SimpleNamespace(
            domain_randomization=True,
            domain_randomization_params={
                "observation_noise": {
                    "enabled": True,
                    "std": 10.0,
                    "clip_low": -0.1,
                    "clip_high": 0.1,
                }
            },
        )
        obs = Data(
            x=torch.zeros(3, 2),
            edge_index=torch.tensor([[0, 1], [1, 2]], dtype=torch.long),
        )

        torch.manual_seed(1)
        noisy_obs = trainer._apply_observation_noise(obs)

        self.assertIsNot(noisy_obs, obs)
        self.assertFalse(torch.equal(noisy_obs.x, obs.x))
        self.assertTrue(torch.equal(noisy_obs.edge_index, obs.edge_index))
        self.assertTrue(torch.equal(obs.x, torch.zeros(3, 2)))
        self.assertTrue(torch.all(noisy_obs.x <= 0.1))
        self.assertTrue(torch.all(noisy_obs.x >= -0.1))

    def test_physical_parameters_are_loaded_from_config(self):
        cfg = graph_test_cfg(
            physical_parameters={
                "node_radius": 0.2,
                "box_size": [0.1, 0.2, 0.3],
                "connector_rod_length": None,
            }
        )

        params = _physical_parameters_from_config(cfg)

        self.assertIsInstance(params, TrussPhysicalParameters)
        self.assertEqual(params.node_radius, 0.2)
        self.assertEqual(params.box_size, [0.1, 0.2, 0.3])
        self.assertIsNone(params.connector_rod_length)

    def test_physical_parameters_can_be_disabled_for_mujoco_truss_gen_defaults(self):
        cfg = graph_test_cfg(
            physical_parameters_enabled=False,
            physical_parameters={
                "node_radius": 0.2,
            },
            domain_randomization=True,
            domain_randomization_params={
                "physical_parameters": {
                    "node_radius": {
                        "enabled": True,
                        "min": 0.3,
                        "max": 0.3,
                    },
                }
            },
        )

        self.assertIsNone(_physical_parameters_from_config(cfg))
        self.assertEqual(_randomized_physical_parameter_overrides(cfg, np.random.default_rng(1)), {})

    def test_physical_parameter_domain_randomization_can_be_toggled_per_field(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            physical_parameters={
                "node_radius": 0.1,
                "box_size": [0.05, 0.05, 0.1],
            },
            domain_randomization_params={
                "physical_parameters": {
                    "node_radius": {
                        "enabled": True,
                        "min": 0.2,
                        "max": 0.2,
                    },
                    "box_size": {
                        "enabled": False,
                        "min": [0.2, 0.2, 0.2],
                        "max": [0.2, 0.2, 0.2],
                    },
                }
            },
        )

        overrides = _randomized_physical_parameter_overrides(cfg, np.random.default_rng(1))
        params = _physical_parameters_from_config(cfg, overrides=overrides)

        self.assertEqual(overrides, {"node_radius": 0.2})
        self.assertEqual(params.node_radius, 0.2)
        self.assertEqual(params.box_size, [0.05, 0.05, 0.1])

        cfg.domain_randomization = False
        self.assertEqual(_randomized_physical_parameter_overrides(cfg, np.random.default_rng(1)), {})

    def test_all_upstream_runtime_randomization_ranges_are_configurable(self):
        upstream_range_fields = {
            name
            for name in DomainRandomizationConfig.__dataclass_fields__
            if name.endswith("_range")
        }
        self.assertEqual(
            set(_RUNTIME_DOMAIN_RANDOMIZATION_FIELDS.values()),
            upstream_range_fields,
        )

        yaml_cfg = OmegaConf.load(ROOT / "config" / "physics" / "domain_randomization.yaml")
        params = yaml_cfg.domain_randomization_params
        self.assertTrue(set(_RUNTIME_DOMAIN_RANDOMIZATION_FIELDS).issubset(params.keys()))
        self.assertIn("hinge_position_kp", params.physical_parameters)

        configured_params = {
            "length_scale": {"enabled": False},
            **{
                name: {"enabled": True, "min": index + 0.25, "max": index + 0.75}
                for index, name in enumerate(_RUNTIME_DOMAIN_RANDOMIZATION_FIELDS)
            },
        }
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params=configured_params,
        )
        randomization = _domain_randomization(cfg, "octahedron", False)

        for index, field_name in enumerate(_RUNTIME_DOMAIN_RANDOMIZATION_FIELDS.values()):
            self.assertEqual(getattr(randomization, field_name), (index + 0.25, index + 0.75))

    def test_legacy_hinge_kp_randomization_path_uses_runtime_range(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "length_scale": {"enabled": False},
                "physical_parameters": {
                    "hinge_position_kp": {
                        "enabled": True,
                        "min": 8.0,
                        "max": 12.0,
                    },
                },
            },
        )

        randomization = _domain_randomization(cfg, "octahedron", True)

        self.assertEqual(randomization.hinge_position_kp_range, (8.0, 12.0))
        self.assertIsNone(randomization.model_factory)

    def test_hinge_kp_randomization_paths_reject_conflicting_ranges(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "length_scale": {"enabled": False},
                "hinge_position_kp": {
                    "enabled": True,
                    "min": 9.0,
                    "max": 11.0,
                },
                "physical_parameters": {
                    "hinge_position_kp": {
                        "enabled": True,
                        "min": 8.0,
                        "max": 12.0,
                    },
                },
            },
        )

        with self.assertRaisesRegex(ValueError, "cannot both be enabled"):
            _domain_randomization(cfg, "octahedron", True)

    def test_abstract_node_mass_randomization_is_independent_per_node(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "length_scale": {"enabled": False},
                "abstract_node_mass_multiplier": {
                    "enabled": True,
                    "min": 0.5,
                    "max": 1.5,
                },
            },
        )
        env = make_env(cfg)
        try:
            unwrapped = env.unwrapped
            nominal_masses = {
                node_name: float(
                    unwrapped.mj_model.model.body_mass[
                        unwrapped.mj_model.node_body_ids[node_name]
                    ]
                )
                for node_name in unwrapped.mj_model.node_names
            }

            _, info = unwrapped.reset(seed=7)
            multipliers = info["domain_randomization"][
                "abstract_node_mass_multipliers"
            ]

            self.assertEqual(list(multipliers), unwrapped.mj_model.node_names)
            self.assertGreater(len({round(value, 8) for value in multipliers.values()}), 1)
            for node_name, multiplier in multipliers.items():
                body_id = unwrapped.mj_model.node_body_ids[node_name]
                self.assertAlmostEqual(
                    float(unwrapped.mj_model.model.body_mass[body_id]),
                    nominal_masses[node_name] * multiplier,
                )
        finally:
            env.close()

    def test_connector_ball_control_observations_flow_into_native_graph(self):
        cfg = graph_test_cfg(
            truss_realistic=True,
            use_control_graph=True,
            control_node_observation_source="connector_ball",
            normalize_observations=False,
            obs_norm=False,
            domain_randomization=False,
            nsubsteps=1,
        )
        env = make_env(cfg)
        try:
            observation = env.reset()
            unwrapped = env.unwrapped
            self.assertEqual(
                unwrapped.config.control_node_observation_source,
                "connector_ball",
            )
            connector_features = get_node_features(
                unwrapped.mj_model,
                graph_view="control",
                control_node_observation_source="connector_ball",
            )
            physical_features = get_node_features(
                unwrapped.mj_model,
                graph_view="control",
                control_node_observation_source="physical_node",
            )
            expected = connector_features.copy()
            expected[:, 0] -= np.mean(connector_features[:, 0])
            expected[:, 1] -= np.mean(connector_features[:, 1])
            np.testing.assert_allclose(observation.x.numpy(), expected, atol=1e-6)
            self.assertFalse(np.allclose(connector_features[:, :3], physical_features[:, :3]))
        finally:
            env.close()

    def test_control_node_observation_source_rejects_unknown_values(self):
        cfg = graph_test_cfg(
            truss_realistic=True,
            use_control_graph=True,
            control_node_observation_source="centroid",
            domain_randomization=False,
        )
        with self.assertRaisesRegex(ValueError, "control_node_observation_source"):
            make_truss_env_config(cfg)

    def test_release_features_reject_incompatible_model_variants(self):
        connector_cfg = graph_test_cfg(
            truss_realistic=False,
            control_node_observation_source="connector_ball",
            domain_randomization=False,
        )
        self.assertEqual(
            make_truss_env_config(connector_cfg).control_node_observation_source,
            "physical_node",
        )

        mass_cfg = graph_test_cfg(
            truss_realistic=True,
            domain_randomization=True,
            domain_randomization_params={
                "length_scale": {"enabled": False},
                "abstract_node_mass_multiplier": {
                    "enabled": True,
                    "min": 0.8,
                    "max": 1.2,
                },
            },
        )
        with self.assertRaisesRegex(ValueError, "truss_realistic=false"):
            make_truss_env_config(mass_cfg)

    def test_eval_interval_crossing_with_batched_steps(self):
        self.assertFalse(OnlineTrainer._crossed_eval_interval(0, 3, 5))
        self.assertTrue(OnlineTrainer._crossed_eval_interval(3, 6, 5))
        self.assertFalse(OnlineTrainer._crossed_eval_interval(6, 9, 5))
        self.assertTrue(OnlineTrainer._crossed_eval_interval(9, 12, 5))

    def test_video_every_n_evals_records_first_then_every_tenth(self):
        trainer = OnlineTrainer.__new__(OnlineTrainer)
        trainer.cfg = SimpleNamespace(save_video=True, video_every_n_evals=10)
        trainer._step = 0
        trainer._eval_count = 0
        recorded = []
        trainer.eval = lambda: recorded.append(trainer._record_video_this_eval) or {
            "episode_reward": 0.0
        }
        trainer.common_metrics = lambda: {}
        trainer.logger = SimpleNamespace(log=lambda *args: None)
        trainer.report_eval_metrics = lambda *args: None

        for _ in range(21):
            trainer._evaluate_and_log()

        self.assertEqual(
            [index for index, should_record in enumerate(recorded) if should_record],
            [0, 10, 20],
        )
        self.assertEqual(trainer._eval_count, 21)

    def test_repeated_truss_envs_reset_and_step(self):
        cfg = flat_test_cfg(
            num_envs=4,
            max_steps=2,
            episode_length=2,
        )
        env = make_env(cfg)
        try:
            self.assertEqual(len(env.env.envs), 4)
            self.assertEqual(cfg.action_dim, 8)
            observations = env.reset_many(env_indices=range(cfg.num_envs))
            actions = [env.rand_act() for _ in range(cfg.num_envs)]
            results = env.step_many(actions, env_indices=range(cfg.num_envs))
            self.assertEqual(len(observations), cfg.num_envs)
            self.assertEqual(len(results), cfg.num_envs)
            for env_idx, (next_obs, reward, done, info) in enumerate(results):
                self.assertEqual(observations[env_idx].shape, next_obs.shape)
                self.assertEqual(info["task"], cfg.task)
                self.assertEqual(info["env_idx"], env_idx)
                self.assertTrue(float(reward) == float(reward))
            for env_idx in range(cfg.num_envs):
                obs = env.reset(task_idx=env_idx)
                action = env.rand_act()
                next_obs, reward, done, info = env.step(action)
                self.assertEqual(obs.shape, next_obs.shape)
                self.assertEqual(action.shape, (cfg.action_dim,))
                self.assertEqual(info["task"], cfg.task)
                self.assertEqual(info["env_idx"], env_idx)
                self.assertNotIn("task_idx", info)
                self.assertTrue(float(reward) == float(reward))
        finally:
            env.close()

    def test_graph_env_reset_and_node_action_step(self):
        cfg = graph_test_cfg()
        env = make_env(cfg)
        try:
            obs = env.reset()
            self.assertIsInstance(obs, Data)
            self.assertEqual(obs.x.shape[0], cfg.num_nodes)
            self.assertEqual(cfg.node_counts, [len(env.unwrapped.mj_model.control_node_names)])
            self.assertEqual(obs.edge_index.shape[0], 2)
            self.assertEqual(cfg.node_action_dim, 1)
            self.assertEqual(cfg.action_dim, cfg.node_action_dim)
            self.assertEqual(
                cfg.num_policy_actions,
                int(obs.action_mask.sum()) * cfg.node_action_dim,
            )
            self.assertEqual(cfg.num_actuators, env.unwrapped.mj_model.model.nu)

            action = env.rand_act()
            next_obs, reward, done, info = env.step(action)
            self.assertIsInstance(next_obs, Data)
            self.assertEqual(action.shape, (cfg.num_nodes, 1))
            self.assertEqual(env.unwrapped._node_action_to_actuator_action(action.numpy()).shape[0], env.unwrapped.mj_model.model.nu)
            self.assertTrue(float(reward) == float(reward))
            self.assertIn("terminated", info)
            self.assertIn("truncated", info)
        finally:
            env.close()

    def test_native_graph_features_flow_from_environment_to_policy(self):
        cfg = graph_test_cfg(
            graph_features={
                "node_roles": True,
                "edge_roles": True,
                "edge_distance": True,
            },
            max_steps=1,
            episode_length=1,
            nsubsteps=1,
        )
        env = make_env(cfg)
        try:
            obs = env.reset()
            self.assertEqual(obs.x.shape[1], 6)
            self.assertEqual(obs.edge_role.shape, (obs.edge_index.shape[1],))
            self.assertEqual(cfg.effective_node_feature_dim, 10)
            self.assertEqual(cfg.edge_feature_dim, 4)

            agent = GNNSAC(cfg)
            action = agent.act(obs, eval_mode=True)
            self.assertEqual(action.shape, (obs.num_nodes, 1))
            self.assertTrue(torch.isfinite(action).all())
        finally:
            env.close()

    def test_native_broken_nodes_are_episode_fixed_labeled_and_unrouted(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {"enabled": True, "probability": 1.0}
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            max_steps=2,
            nsubsteps=1,
        )
        env = make_env(cfg)
        try:
            obs = env.reset()
            core = env.unwrapped
            base_active = ~core._base_passive_node_mask
            broken = core._broken_node_mask.copy()

            self.assertFalse(np.any(broken[~base_active]))
            self.assertEqual(int(broken.sum()), int(base_active.sum()) - 1)
            np.testing.assert_array_equal(
                obs.action_mask.numpy(), base_active & ~broken
            )

            normalized, _ = core._control_graph_node_action_to_actuator_ctrl(
                np.ones(core.action_space.shape, dtype=np.float32)
            )
            np.testing.assert_array_equal(normalized[broken], 0.0)

            next_obs, reward, _, info = env.step(
                torch.ones(core.action_space.shape, dtype=torch.float32)
            )
            np.testing.assert_array_equal(core._broken_node_mask, broken)
            np.testing.assert_array_equal(next_obs.action_mask.numpy(), obs.action_mask.numpy())
            np.testing.assert_array_equal(info["broken_node_mask"], broken)
            self.assertEqual(info["broken_node_count"], int(broken.sum()))
            self.assertTrue(torch.isfinite(reward))

            core.set_broken_nodes_sampling_enabled(False)
            np.testing.assert_array_equal(core._broken_node_mask, broken)
            intact_obs = env.reset()
            self.assertFalse(np.any(core._broken_node_mask))
            np.testing.assert_array_equal(
                intact_obs.action_mask.numpy(), base_active
            )

            core.set_broken_nodes_sampling_enabled(True)
            randomized_obs = env.reset()
            self.assertEqual(int(core._broken_node_mask.sum()), int(base_active.sum()) - 1)
            np.testing.assert_array_equal(
                randomized_obs.action_mask.numpy(),
                base_active & ~core._broken_node_mask,
            )
        finally:
            env.close()

    def test_native_repeated_env_regime_split_locks_standard_slots(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {
                    "enabled": True, "probability": 1.0, "regime_fraction": 0.5,
                },
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            max_steps=2,
            nsubsteps=1,
            num_envs=4,
        )
        env = make_env(cfg)
        try:
            env.reset_many()
            # make_env wraps the RepeatedEnvWrapper in a TensorWrapper; unwrap
            # one layer to reach the per-slot env list.
            repeated = env.env
            action = torch.ones(repeated.envs[0].unwrapped.action_space.shape, dtype=torch.float32)
            for _ in range(2):
                results = env.step_many([action] * env.num_envs)
                regimes = [info["regime"] for _, _, _, info in results]
                # regime_fraction=0.5 over 4 slots deterministically locks the
                # first half standard and the second half broken-eligible.
                self.assertEqual(regimes, ["standard", "standard", "broken", "broken"])
                for env_idx, (_, _, _, info) in enumerate(results):
                    core = repeated.envs[env_idx].unwrapped
                    if info["regime"] == "standard":
                        self.assertFalse(np.any(core._broken_node_mask))
                    else:
                        self.assertGreater(int(core._broken_node_mask.sum()), 0)
                env.reset_many()
        finally:
            env.close()

    def test_native_broken_node_sampling_is_seed_reproducible(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {"enabled": True, "probability": 0.5}
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            nsubsteps=1,
        )
        first = make_env(cfg)
        second = make_env(cfg)
        try:
            _, first_info = first.unwrapped.reset(seed=123)
            _, second_info = second.unwrapped.reset(seed=123)
            np.testing.assert_array_equal(
                first.unwrapped._broken_node_mask,
                second.unwrapped._broken_node_mask,
            )
            np.testing.assert_array_equal(
                first_info["domain_randomization"]["broken_node_mask"],
                second_info["domain_randomization"]["broken_node_mask"],
            )
            self.assertEqual(
                first_info["domain_randomization"]["broken_node_count"],
                int(first.unwrapped._broken_node_mask.sum()),
            )
        finally:
            first.close()
            second.close()

    def test_native_broken_node_sampling_uses_config_seed_on_wrapper_reset(self):
        cfg = graph_test_cfg(
            seed=314,
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {"enabled": True, "probability": 0.5}
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            nsubsteps=1,
        )
        ordinary = make_env(cfg)
        explicitly_seeded = make_env(cfg)
        try:
            ordinary.reset()
            explicitly_seeded.unwrapped.reset(seed=cfg.seed)

            np.testing.assert_array_equal(
                ordinary.unwrapped._broken_node_mask,
                explicitly_seeded.unwrapped._broken_node_mask,
            )
            self.assertEqual(
                ordinary.unwrapped.np_random.bit_generator.state,
                explicitly_seeded.unwrapped.np_random.bit_generator.state,
            )

            ordinary.reset()
            explicitly_seeded.unwrapped.reset()
            np.testing.assert_array_equal(
                ordinary.unwrapped._broken_node_mask,
                explicitly_seeded.unwrapped._broken_node_mask,
            )
            self.assertEqual(
                ordinary.unwrapped.np_random.bit_generator.state,
                explicitly_seeded.unwrapped.np_random.bit_generator.state,
            )
        finally:
            ordinary.close()
            explicitly_seeded.close()

    def test_native_config_seed_is_offset_by_environment_rank(self):
        cfg = graph_test_cfg(
            seed=271,
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {"enabled": True, "probability": 0.5}
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            nsubsteps=1,
        )
        ranked = MujocoPresetGraphEnv(cfg, rank=3)
        explicitly_seeded = MujocoPresetGraphEnv(cfg, rank=0)
        try:
            ranked.reset()
            explicitly_seeded.reset(seed=cfg.seed + 3)

            np.testing.assert_array_equal(
                ranked._broken_node_mask,
                explicitly_seeded._broken_node_mask,
            )
            self.assertEqual(
                ranked.np_random.bit_generator.state,
                explicitly_seeded.np_random.bit_generator.state,
            )
        finally:
            ranked.close()
            explicitly_seeded.close()

    def test_repeated_native_broken_node_streams_are_distinct_and_reproducible(self):
        cfg_kwargs = dict(
            seed=811,
            num_envs=3,
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {"enabled": True, "probability": 0.5}
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            nsubsteps=1,
        )
        first = make_env(graph_test_cfg(**cfg_kwargs))
        second = make_env(graph_test_cfg(**cfg_kwargs))
        try:
            first.reset_many(env_indices=range(3))
            second.reset_many(env_indices=range(3))

            first_cores = [component.unwrapped for component in first.env.envs]
            second_cores = [component.unwrapped for component in second.env.envs]
            self.assertEqual(
                [core._initial_reset_seed for core in first_cores],
                [cfg_kwargs["seed"] + env_idx for env_idx in range(3)],
            )
            for first_core, second_core in zip(first_cores, second_cores):
                np.testing.assert_array_equal(
                    first_core._broken_node_mask,
                    second_core._broken_node_mask,
                )
                self.assertEqual(
                    first_core.np_random.bit_generator.state,
                    second_core.np_random.bit_generator.state,
                )

            states = [core.np_random.bit_generator.state for core in first_cores]
            self.assertEqual(len({repr(state) for state in states}), len(states))
        finally:
            first.close()
            second.close()

    def test_native_broken_nodes_zero_probability_preserves_active_mask(self):
        cfg = graph_test_cfg(
            domain_randomization=True,
            domain_randomization_params={
                "broken_nodes": {"enabled": True, "probability": 0.0}
            },
            graph_features={"node_roles": True},
            use_control_graph=True,
            nsubsteps=1,
        )
        env = make_env(cfg)
        try:
            obs = env.reset()
            core = env.unwrapped
            self.assertFalse(np.any(core._broken_node_mask))
            np.testing.assert_array_equal(
                obs.action_mask.numpy(), ~core._base_passive_node_mask
            )
            _, _, _, info = env.step(torch.ones(env.action_space.shape))
            self.assertEqual(info["broken_node_count"], 0)
        finally:
            env.close()

    def test_graph_env_scale_changes_generated_robot_size(self):
        base_env = make_env(
            graph_test_cfg(
                task="truss-graph",
                scale=1.0,
                max_steps=2,
                nsubsteps=1,
                domain_randomization=False,
            )
        )
        scaled_env = make_env(
            graph_test_cfg(
                task="truss-graph",
                scale=2.0,
                max_steps=2,
                nsubsteps=1,
                domain_randomization=False,
            )
        )
        try:
            base_dims = np.asarray(base_env.unwrapped.mj_model.initial_bounding_box_dimensions)
            scaled_dims = np.asarray(scaled_env.unwrapped.mj_model.initial_bounding_box_dimensions)
            np.testing.assert_allclose(scaled_dims, base_dims * 2.0, rtol=1e-5, atol=1e-6)
        finally:
            base_env.close()
            scaled_env.close()

    def test_control_graph_mode_uses_same_graph_for_simple_and_realistic(self):
        env_stats = []
        for topology in ["octahedron", "octahedron:realistic"]:
            cfg = graph_test_cfg(
                task="truss-graph",
                truss_topology=topology,
                use_control_graph=True,
                max_steps=2,
                nsubsteps=1,
                domain_randomization=False,
            )
            env = make_env(cfg)
            try:
                obs = env.reset()
                self.assertIsInstance(obs, Data)
                self.assertEqual(obs.edge_index.shape[0], 2)
                self.assertEqual(obs.x.shape[0], env.action_space.shape[0])
                self.assertTrue(torch.equal(
                    obs.action_mask,
                    torch.as_tensor(
                        ~np.asarray(
                            env.unwrapped.node_velocity_controller.passive_node_mask,
                            dtype=bool,
                        )
                    ),
                ))
                self.assertEqual(env.action_space.shape[1], cfg.node_action_dim)
                self.assertEqual(
                    cfg.num_policy_actions,
                    int(obs.action_mask.sum()) * cfg.node_action_dim,
                )

                action = env.rand_act()
                next_obs, reward, done, info = env.step(action)
                self.assertIsInstance(next_obs, Data)
                self.assertEqual(action.shape, env.action_space.shape)
                self.assertTrue(float(reward) == float(reward))
                self.assertIn("terminated", info)
                self.assertIn("truncated", info)
                env_stats.append((obs.x.shape[0], tuple(env.action_space.shape), tuple(obs.edge_index.shape)))
            finally:
                env.close()

        self.assertEqual(env_stats[0], env_stats[1])

    def test_control_graph_mode_uses_node_velocity_controller(self):
        cfg = graph_test_cfg(
            task="truss-graph",
            truss_topology="octahedron",
            use_control_graph=True,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
        )
        env = make_env(cfg)
        try:
            env.reset()
            action = env.rand_act()
            normalized_node_action, ctrl = env.unwrapped._control_graph_node_action_to_actuator_ctrl(action.numpy())
            self.assertEqual(normalized_node_action.shape[0], env.action_space.shape[0])
            self.assertEqual(ctrl.shape[0], len(env.unwrapped.mj_model.external_actuator_ids))

            def fail_legacy_node_sum(_action):
                raise AssertionError("legacy node-action summation should not be used")

            env.unwrapped._node_action_to_actuator_action = fail_legacy_node_sum
            next_obs, reward, done, info = env.step(action)
            self.assertIsInstance(next_obs, Data)
            self.assertEqual(next_obs.rigidity.shape, (1,))
            self.assertTrue(torch.isfinite(next_obs.rigidity).all())
            self.assertGreaterEqual(float(next_obs.rigidity.item()), 0.0)
            self.assertAlmostEqual(
                float(next_obs.rigidity.item()),
                float(info["critical_eig"]),
                places=5,
            )
            self.assertTrue(float(reward) == float(reward))
            self.assertIn("terminated", info)
            self.assertIn("truncated", info)
        finally:
            env.close()

    def test_control_graph_energy_penalizes_routed_actuator_commands(self):
        cfg = graph_test_cfg(
            task="truss-graph",
            truss_topology="octahedron",
            use_control_graph=True,
            speed=0.05,
            forward_weight=0.0,
            energy_weight=0.1,
            alive_bonus=0.0,
            rigidity_weight=0.0,
            slip_weight=0.0,
            collapse_penalty=0.0,
            critical_eig_threshold=0.0,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
        )
        env = make_env(cfg)
        try:
            env.reset()
            action = np.linspace(-1.0, 1.0, env.action_space.shape[0], dtype=np.float32)
            action = action.reshape(env.action_space.shape)
            _, expected_ctrl = env.unwrapped._control_graph_node_action_to_actuator_ctrl(action)

            _, reward, _, info = env.step(torch.as_tensor(action))

            expected_penalty = float(np.sum(np.square(expected_ctrl)))
            self.assertAlmostEqual(float(info["energy_penalty_raw"]), expected_penalty)
            self.assertAlmostEqual(float(info["energy"]), -cfg.energy_weight * expected_penalty)
            self.assertAlmostEqual(float(reward), float(info["energy"]), places=6)
            self.assertNotAlmostEqual(
                expected_penalty,
                float(np.sum(np.square(action))),
            )
        finally:
            env.close()

    def test_graph_rigidity_reward_uses_first_non_rigid_eigenvalue(self):
        cfg = graph_test_cfg(
            rigidity_weight=2.5,
            forward_weight=0.0,
            energy_weight=0.0,
            alive_bonus=0.0,
            slip_weight=0.0,
            critical_eig_threshold=0.0,
        )
        env = make_env(cfg)
        try:
            unwrapped = env.unwrapped
            self.assertFalse(getattr(unwrapped.mj_model, "wcrm", True))

            unwrapped._initial_critical_eig = 0.5
            unwrapped.mj_model._critical_eig = lambda: 0.25
            unwrapped.mj_model.collapse_check = lambda: 99.0
            unwrapped.mj_model.get_forward_velocity = lambda: 0.0
            unwrapped.mj_model.get_slip_penalty = lambda height: 0.0

            action = np.zeros(unwrapped.mj_model.model.nu, dtype=np.float32)
            reward, info, terminated = unwrapped._compute_reward(action)

            self.assertFalse(terminated)
            self.assertEqual(info["critical_eig"], 0.5)
            self.assertEqual(info["critical_eig_raw"], 0.25)
            self.assertAlmostEqual(info["rigidity"], 2.5 * 0.5)
            self.assertAlmostEqual(reward, 2.5 * 0.5)
        finally:
            env.close()

    def test_graph_collapse_threshold_uses_normalized_rigidity(self):
        cfg = graph_test_cfg(
            rigidity_weight=0.0,
            forward_weight=0.0,
            energy_weight=0.0,
            alive_bonus=0.0,
            slip_weight=0.0,
            critical_eig_threshold=0.6,
        )
        env = make_env(cfg)
        try:
            unwrapped = env.unwrapped
            unwrapped._initial_critical_eig = 0.5
            unwrapped.mj_model._critical_eig = lambda: 0.25
            unwrapped.mj_model.get_forward_velocity = lambda: 0.0
            unwrapped.mj_model.get_slip_penalty = lambda height: 0.0

            action = np.zeros(unwrapped.mj_model.model.nu, dtype=np.float32)
            _, info, terminated = unwrapped._compute_reward(action)

            self.assertTrue(terminated)
            self.assertEqual(info["critical_eig"], 0.5)
            self.assertEqual(info["critical_eig_raw"], 0.25)
            self.assertTrue(info["terminated_by_collapse"])
        finally:
            env.close()

    def test_graph_terminal_velocity_uses_executed_substep_duration(self):
        cfg = graph_test_cfg(
            rigidity_weight=0.0,
            forward_weight=1.0,
            energy_weight=0.0,
            alive_bonus=0.0,
            slip_weight=0.0,
            collapse_penalty=0.0,
            critical_eig_threshold=0.6,
            max_forward_velocity=None,
        )
        env = make_env(cfg)
        try:
            unwrapped = env.unwrapped
            unwrapped._initial_critical_eig = 0.5
            unwrapped.mj_model._critical_eig = lambda: 0.25
            unwrapped.mj_model.get_slip_penalty = lambda height: 0.0
            unwrapped.mj_model.initial_bounding_box_diagonal = 1.0
            unwrapped.mj_model.model.opt.timestep = 0.01
            unwrapped._center_of_mass = lambda: np.array([-0.05, 0.0, 0.0])

            action = np.zeros(unwrapped.mj_model.model.nu, dtype=np.float32)
            reward, info, terminated = unwrapped._compute_reward(
                action,
                previous_com=np.zeros(3),
                substeps_executed=5,
            )

            self.assertTrue(terminated)
            self.assertAlmostEqual(info["com_delta_x"], -0.05)
            self.assertAlmostEqual(info["forward_velocity_raw"], -1.0)
            self.assertAlmostEqual(info["forward_velocity"], -1.0)
            self.assertAlmostEqual(info["forward"], -1.0)
            self.assertAlmostEqual(reward, -1.0)
        finally:
            env.close()

    def test_unified_graph_env_supports_representative_mujoco_truss_gen_presets(self):
        # PRESETS now contains hundreds of enumerated Henneberg variants. Their
        # exhaustive generation belongs to mujoco-truss-gen's own test suite;
        # cover every preset family at this integration boundary.
        representative_presets = [
            "octahedron",
            "tetrahedron",
            "icosahedron",
            "solar_array",
            "henneberg_n5_1tube",
            "usevitch_1514879",
        ]
        self.assertTrue(set(representative_presets).issubset(PRESETS))
        for topology in representative_presets:
            with self.subTest(topology=topology):
                cfg = graph_test_cfg(
                    task="truss-graph",
                    truss_topology=topology,
                    max_steps=2,
                    nsubsteps=1,
                    domain_randomization=False,
                )
                env = make_env(cfg)
                try:
                    obs = env.reset()
                    self.assertIsInstance(obs, Data)
                    self.assertGreater(obs.num_nodes, 0)
                    self.assertEqual(obs.x.shape[1], 6)
                    self.assertEqual(obs.edge_index.shape[0], 2)

                    action = env.rand_act()
                    next_obs, reward, done, info = env.step(action)
                    self.assertIsInstance(next_obs, Data)
                    self.assertEqual(action.shape, (obs.num_nodes, 1))
                    self.assertTrue(float(reward) == float(reward))
                    self.assertIn("terminated", info)
                    self.assertIn("truncated", info)
                finally:
                    env.close()

    def test_graph_multitask_octahedron_and_tetrahedron_step(self):
        cfg = graph_test_cfg(
            multitask=True,
            tasks=["octahedron-graph-right", "tetrehedron-graph-right"],
            num_envs=1,
        )
        env = make_env(cfg)
        try:
            self.assertEqual(env.num_envs, 2)
            observations = env.reset_many(env_indices=[0, 1])
            control_node_counts = [
                len(component.unwrapped.mj_model.control_node_names)
                for component in env.env.envs
            ]
            self.assertEqual(control_node_counts, [12, 8])
            self.assertEqual(cfg.node_counts, control_node_counts)
            self.assertEqual([obs.num_nodes for obs in observations], control_node_counts)

            actions = [env.rand_act(env_idx=0), env.rand_act(env_idx=1)]
            self.assertEqual(
                [tuple(action.shape) for action in actions],
                [(node_count, 1) for node_count in control_node_counts],
            )

            results = env.step_many(actions, env_indices=[0, 1])
            self.assertEqual([result[0].num_nodes for result in results], control_node_counts)
            self.assertEqual([result[3]["task"] for result in results], cfg.tasks)
            self.assertEqual([result[3]["env_idx"] for result in results], [0, 1])
            self.assertEqual([result[3]["task_idx"] for result in results], [0, 1])
        finally:
            env.close()

    def test_graph_topology_list_builds_multitask_envs(self):
        cfg = graph_test_cfg(
            task="truss-graph",
            truss_topologies=["octahedron", "tetrahedron"],
            multitask=False,
            num_envs=1,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
        )
        env = make_env(cfg)
        try:
            self.assertEqual(env.num_envs, 2)
            self.assertEqual(cfg.tasks, ["truss-graph:octahedron", "truss-graph:tetrahedron"])

            observations = env.reset_many(env_indices=[0, 1])
            control_node_counts = [
                len(component.unwrapped.mj_model.control_node_names)
                for component in env.env.envs
            ]
            self.assertEqual(control_node_counts, [12, 8])
            self.assertEqual(cfg.node_counts, control_node_counts)
            self.assertEqual([obs.num_nodes for obs in observations], control_node_counts)

            actions = [env.rand_act(env_idx=0), env.rand_act(env_idx=1)]
            self.assertEqual(
                [tuple(action.shape) for action in actions],
                [(node_count, 1) for node_count in control_node_counts],
            )

            results = env.step_many(actions, env_indices=[0, 1])
            self.assertEqual([result[0].num_nodes for result in results], control_node_counts)
            self.assertEqual([result[3]["task"] for result in results], cfg.tasks)
        finally:
            env.close()

    def test_graph_topology_list_allows_variable_edge_role_spaces(self):
        cfg = graph_test_cfg(
            task="truss-graph",
            truss_topologies=["tetrahedron", "octahedron", "henneberg_n6_1tube_2"],
            multitask=False,
            num_envs=1,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
            graph_features={"edge_roles": True},
        )
        env = make_env(cfg)
        try:
            observations = env.reset_many(env_indices=[0, 1, 2])
            self.assertEqual([obs.num_nodes for obs in observations], [8, 12, 13])
            for obs in observations:
                self.assertEqual(obs.edge_role.shape, (obs.edge_index.shape[1],))
        finally:
            env.close()

    def test_graph_topology_list_accepts_realistic_variant_suffix(self):
        cfg = graph_test_cfg(
            task="truss-graph",
            truss_topologies=["octahedron", "octahedron:realistic", "solar_array"],
            multitask=False,
            num_envs=1,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
        )
        env = make_env(cfg)
        try:
            self.assertEqual(
                cfg.tasks,
                [
                    "truss-graph:octahedron",
                    "truss-graph:octahedron:realistic",
                    "truss-graph:solar_array",
                ],
            )
            observations = env.reset_many(env_indices=[0, 1, 2])
            self.assertEqual([obs.x.shape[1] for obs in observations], [6, 6, 6])

            actions = [env.rand_act(env_idx=idx) for idx in range(3)]
            results = env.step_many(actions, env_indices=[0, 1, 2])
            self.assertEqual([result[3]["task"] for result in results], cfg.tasks)
            self.assertTrue(all(float(result[1]) == float(result[1]) for result in results))
        finally:
            env.close()

    def test_unified_mlp_env_single_topology_reset_and_step(self):
        cfg = flat_test_cfg(
            task="truss-mlp",
            truss_topology="octahedron",
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
        )
        env = make_env(cfg)
        try:
            obs = env.reset()
            action = env.rand_act()
            next_obs, reward, done, info = env.step(action)

            self.assertEqual(obs.shape, next_obs.shape)
            self.assertEqual(action.shape, (cfg.action_dim,))
            self.assertTrue(float(reward) == float(reward))
            self.assertIn("terminated", info)
            self.assertIn("truncated", info)
        finally:
            env.close()

    def test_unified_mlp_env_rejects_mismatched_topology_list(self):
        cfg = flat_test_cfg(
            task="truss-mlp",
            truss_topologies=["octahedron", "tetrahedron"],
            multitask=False,
            num_envs=1,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
        )

        with self.assertRaisesRegex(ValueError, "observation space|action space"):
            make_env(cfg)

    def test_multitask_eval_records_each_task_video_key(self):
        class DummyEnv:
            num_envs = 2

            def __init__(self):
                self.active_env_idx = None
                self.reset_task_indices = []

            def reset(self, task_idx=None):
                self.active_env_idx = task_idx
                self.reset_task_indices.append(task_idx)
                return torch.tensor([float(task_idx)])

            def step(self, action):
                info = {
                    "success": float(self.active_env_idx),
                    "terminated": torch.tensor(0.0),
                    "truncated": torch.tensor(1.0),
                }
                reward = torch.tensor(float(self.active_env_idx + 1))
                return torch.tensor([float(self.active_env_idx)]), reward, True, info

            def render(self):
                return np.zeros((4, 4, 3), dtype=np.uint8)

        class DummyAgent:
            model = "dummy"

            def act(self, obs, t0=False, eval_mode=False):
                return torch.tensor([0.0])

        class DummyVideo:
            def __init__(self):
                self.saved_keys = []

            def init(self, env, enabled=True):
                return

            def record(self, env):
                return

            def save(self, step, key="videos/eval_video"):
                self.saved_keys.append(key)

        class DummyLogger:
            def __init__(self):
                self.video = DummyVideo()

        cfg = SimpleNamespace(
            eval_episodes=1,
            save_video=True,
            multitask=True,
            tasks=["octahedron-graph-right", "tetrehedron-graph-right"],
            resume_from_checkpoint=None,
            work_dir=str(ROOT / "logs" / "test-smoke"),
        )
        env = DummyEnv()
        logger = DummyLogger()
        trainer = OnlineTrainer(cfg=cfg, env=env, agent=DummyAgent(), buffer=None, logger=logger)

        metrics = trainer.eval()

        self.assertEqual(env.reset_task_indices, [0, 1])
        self.assertEqual(
            logger.video.saved_keys,
            [
                "videos/eval_video/octahedron-graph-right",
                "videos/eval_video/tetrehedron-graph-right",
            ],
        )
        self.assertEqual(metrics["octahedron-graph-right_episode_reward"], 1.0)
        self.assertEqual(metrics["tetrehedron-graph-right_episode_reward"], 2.0)
        self.assertEqual(metrics["episode_reward"], 1.5)

    def test_gnn_sac_update_smoke(self):
        cfg = graph_test_cfg(message_attention=True)
        env = make_env(cfg)
        try:
            agent = GNNSAC(cfg)
            buffer = GNNBuffer(cfg)
            self.assertEqual(agent.target_entropy, -float(cfg.num_policy_actions))

            obs0 = env.reset()
            action0 = agent.act(obs0)
            obs1, reward1, _, info1 = env.step(action0)
            action1 = env.rand_act()
            obs2, reward2, _, info2 = env.step(action1)

            episode = [
                {"obs": obs0, "action": action0, "reward": reward1, "terminated": info1["terminated"]},
                {"obs": obs1, "action": action1, "reward": reward2, "terminated": info2["terminated"]},
                {"obs": obs2, "action": action1, "reward": reward2, "terminated": info2["terminated"]},
            ]
            buffer.add(episode)
            obs, action, reward, terminated, next_obs = buffer.sample()

            self.assertEqual(action.shape[1], 1)
            self.assertEqual(reward.shape[0], cfg.batch_size)
            self.assertEqual(terminated.shape[0], cfg.batch_size)
            self.assertEqual(obs.x.shape[0], next_obs.x.shape[0])

            update_info = agent.update(buffer)
            self.assertIn("value_loss", update_info)
            self.assertIn("pi_loss", update_info)
            self.assertIn("alpha", update_info)
            self.assertIsNotNone(agent.model._pi.attention_score.weight.grad)
            for critic in agent.model._Qs.modules_list:
                self.assertIsNotNone(critic.attention_score.weight.grad)
        finally:
            env.close()

    def test_padded_mlp_steps_mixed_control_graph_topologies(self):
        cfg = graph_test_cfg(
            task="truss-graph",
            truss_topologies=["tetrahedron", "octahedron"],
            multitask=False,
            num_envs=1,
            max_steps=2,
            nsubsteps=1,
            domain_randomization=False,
            use_virtual_node=False,
            pcgrad=False,
            padded_mlp_max_nodes=21,
            padded_mlp_hidden_dims=[16, 16],
            target_entropy=-1,
        )
        env = make_env(cfg)
        try:
            observations = env.reset_many(env_indices=[0, 1])
            agent = PaddedMLPSAC(cfg)
            actions = agent.act_batch(observations, eval_mode=True)
            results = env.step_many(actions, env_indices=[0, 1])

            self.assertEqual([obs.num_nodes for obs in observations], [8, 12])
            self.assertEqual([tuple(action.shape) for action in actions], [(8, 1), (12, 1)])
            for observation, action in zip(observations, actions):
                torch.testing.assert_close(
                    action[~observation.action_mask],
                    torch.zeros_like(action[~observation.action_mask]),
                )
            self.assertTrue(all(float(result[1]) == float(result[1]) for result in results))
        finally:
            env.close()


if __name__ == "__main__":
    unittest.main()
