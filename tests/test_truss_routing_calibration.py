import contextlib
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from scripts import calibrate_truss_routing as calibration
from real_robot_infer import SerialVelocityCommandFormatter, TrackerLayout
from replay_real_robot_commands import _build_environment, _command_action
from sim_to_real_io import parse_firmware_command
from tests.test_gnn_mujoco_truss_gen_smoke import graph_test_cfg


class RoutingCalibrationTest(unittest.TestCase):
    def setUp(self):
        self.graph = calibration.load_triangle_graph_definition(
            calibration.ROOT / "config/tracker_maps/robot_def.json"
        )
        self.rollers = calibration.rollers_in_order(self.graph)

    def test_expected_matrix_uses_simulator_tube_order_and_firmware_roller_order(self):
        self.assertEqual([roller.roller_id for roller in self.rollers],
                         ["02", "01", "03", "04", "05", "06", "07", "08"])
        expected = calibration.build_matrix(
            len(self.graph.actuator_edges),
            [(roller, roller.expected_sign) for roller in self.rollers],
        )
        cfg = graph_test_cfg(truss_topology="octahedron:realistic", domain_randomization=False)
        env, _ = _build_environment(cfg, self.graph)
        self.addCleanup(env.close)
        controller = env.node_velocity_controller
        row_indices = {
            (edge.from_node, edge.to_node): index for index, edge in enumerate(controller.edges)
        }
        simulated = controller.incidence_matrix[np.ix_(
            [row_indices[edge] for edge in self.graph.actuator_edges],
            [controller.node_index[roller.control_node] for roller in self.rollers],
        )]
        np.testing.assert_array_equal(expected, simulated)
        order = list(reversed(self.graph.serial_node_order))
        self.assertEqual(calibration.rollers_in_order(self.graph, order), self.rollers[::-1])
        with self.assertRaises(ValueError):
            calibration.rollers_in_order(self.graph, order[:-1])

    def test_cli_preview_emits_eight_one_hot_five_second_commands(self):
        stdout = io.StringIO()
        with patch("sys.argv", ["calibrate", "--ticks", "90"]), contextlib.redirect_stdout(stdout):
            self.assertEqual(calibration.main(), 0)
        messages = [line.split(" — ")[-1] for line in stdout.getvalue().splitlines()]
        self.assertEqual(len(messages), 8)
        for slot, message in enumerate(messages):
            ticks = ["0"] * 8
            ticks[slot] = "-90" if slot in (1, 2, 3, 6) else "90"
            self.assertEqual(message, f"VEL_DUR:{','.join(ticks)}:5")

    def test_inference_and_replay_round_trip_the_hardware_calibration(self):
        tracker_maps = calibration.ROOT / "config/tracker_maps"
        layout = TrackerLayout.from_files(
            str(tracker_maps / "vive_serial_map.json"), str(tracker_maps / "robot_def.json")
        )
        formatter = SerialVelocityCommandFormatter(
            layout.node_names, layout.action_mask, layout.serial_node_order,
            max_velocity_ticks_per_second=100,
            duration_seconds=5,
            reversed_command_nodes=layout.reversed_command_nodes,
        )
        action = np.zeros(len(layout.node_names))
        for roller in self.rollers:
            action[layout.node_names.index(roller.control_node)] = 0.2
        command = parse_firmware_command(formatter.velocity_command(action))
        self.assertEqual(command.ticks, (20, -20, -20, -20, 20, 20, -20, 20))
        np.testing.assert_allclose(_command_action(command, self.graph, 100)[:, 0], action)

    def test_live_session_records_actual_roller_and_preserves_unmeasured_columns(self):
        answers = ["", "out 03", "s", "", "?", "q"]
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "routing.json"
            args = ["calibrate", "--ticks", "90", "--port", "fake", "--output", str(output)]
            with (
                patch("sys.argv", args),
                patch("builtins.input", side_effect=answers),
                patch.object(calibration, "SerialCommandTransport") as serial,
                patch.object(calibration.time, "sleep") as sleep,
                contextlib.redirect_stdout(io.StringIO()) as stdout,
            ):
                transport = serial.return_value
                transport.last_delivery_result = {"status": "acknowledged", "failed_nodes": {}}
                self.assertEqual(calibration.main(), 0)
                transport.emergency_stop.assert_called_once_with(
                    "VEL_DUR:0,0,0,0,0,0,0,0:0", reason="calibration exit"
                )
                transport.close.assert_called_once()
                self.assertEqual(sleep.call_count, 2)
                self.assertEqual(
                    [call.args[0] for call in transport.send.call_args_list],
                    ["VEL_DUR:90,0,0,0,0,0,0,0:5", "VEL_DUR:0,0,-90,0,0,0,0,0:5"],
                )
                self.assertIn("Routing mismatches: 1.", stdout.getvalue())
            result = json.loads(output.read_text())
        moved_row = self.rollers[2].tube_row
        self.assertEqual([row[0] for row in result["observed_matrix"]],
                         [int(row == moved_row) for row in range(8)])
        self.assertTrue(all(row[1:] == [None] * 7 for row in result["observed_matrix"]))

    def test_failed_or_interrupted_pulse_stops_and_saves_partial_results(self):
        for failure in (KeyboardInterrupt(), RuntimeError("serial failure"), None):
            with self.subTest(failure=failure), tempfile.TemporaryDirectory() as directory:
                output = Path(directory) / "routing.json"
                args = ["calibrate", "--ticks", "90", "--port", "fake", "--output", str(output)]
                with (
                    patch("sys.argv", args),
                    patch("builtins.input", return_value="") as prompt,
                    patch.object(calibration, "SerialCommandTransport") as serial,
                    contextlib.redirect_stdout(io.StringIO()),
                    contextlib.redirect_stderr(io.StringIO()),
                ):
                    transport = serial.return_value
                    transport.send.side_effect = failure
                    transport.last_delivery_result = {
                        "status": "acknowledged", "failed_nodes": {"1:node": 3},
                    }
                    self.assertEqual(calibration.main(), 130 if isinstance(failure, KeyboardInterrupt) else 1)
                    prompt.assert_called_once()
                    transport.emergency_stop.assert_called_once()
                    transport.close.assert_called_once()
                result = json.loads(output.read_text())
                self.assertEqual(result["observed_matrix"], [[None] * 8 for _ in range(8)])
