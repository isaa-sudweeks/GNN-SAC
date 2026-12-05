#!/usr/bin/env python3
"""Measure signed tube routing with one positive roller pulse at a time."""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys
import time

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sac"))

from real_robot_infer import SerialCommandTransport, SerialVelocityCommandFormatter
from sim_to_real_io import TriangleGraphDefinition, load_triangle_graph_definition


PULSE_SECONDS = 5
MAX_TICKS = 1800
DIRECTIONS = {"out": 1, "in": -1, "0": 0}


@dataclass(frozen=True)
class Roller:
    roller_id: str
    triangle: str
    logical_node: str
    control_node: str
    passive_node: str
    tube_row: int
    expected_sign: int

    @property
    def label(self) -> str:
        return (
            f"roller {self.roller_id}, {self.triangle}, "
            f"{self.logical_node} toward passive {self.passive_node}"
        )


def rollers_in_order(
    graph: TriangleGraphDefinition, serial_order: list[str] | None = None
) -> list[Roller]:
    """Resolve one physical roller and one simulator tendon per serial slot."""
    if graph.serial_node_order is None:
        raise ValueError("The robot definition must include roller numbers")
    order = serial_order if serial_order is not None else graph.serial_node_order
    if len(order) != len(graph.serial_node_order) or set(order) != set(graph.serial_node_order):
        raise ValueError("--serial-node-order must list each actuated control node exactly once")

    routes = {}
    for row, (source, target) in enumerate(graph.actuator_edges):
        routes[source] = (row, -1)
        routes[target] = (row, 1)
    definition_by_triangle = {item["name"]: item for item in graph.raw["triangles"]}
    rollers = {}
    for triangle, logical, control in graph.control_node_occurrences:
        passive = graph.passive_nodes[triangle]
        if logical == passive:
            continue
        row, sign = routes[control]
        roller_id = str(definition_by_triangle[triangle]["rollers"][logical])
        rollers[control] = Roller(roller_id, triangle, logical, control, passive, row, sign)
    return [rollers[node] for node in order]


def build_matrix(
    row_count: int, observations: list[tuple[Roller, int] | None]
) -> list[list[int | None]]:
    """Put tube rows in simulator order and columns in firmware command order."""
    matrix = [[None] * len(observations) for _ in range(row_count)]
    for column, entry in enumerate(observations):
        if entry is not None:
            roller, sign = entry
            for row in range(row_count):
                matrix[row][column] = sign if row == roller.tube_row else 0
    return matrix


def read_observation(expected: Roller, rollers: list[Roller]) -> tuple[Roller, int] | None:
    """Read direction on the side of the moving roller that faces its passive node."""
    by_number = {int(roller.roller_id): roller for roller in rollers}
    while True:
        answer = input("Tube direction [in/out/0/? or in/out followed by actual roller ID]: ")
        parts = answer.lower().split()
        if parts == ["?"]:
            return None
        if len(parts) == 1 and parts[0] in DIRECTIONS:
            return expected, DIRECTIONS[parts[0]]
        if len(parts) == 2 and parts[0] in ("in", "out") and parts[1].isdecimal():
            actual = by_number.get(int(parts[1]))
            if actual is not None:
                return actual, DIRECTIONS[parts[0]]
        print("Enter in, out, 0 for no movement, or ? for an unclear or multiple-roller result.")


def run_pulses(
    rollers: list[Roller],
    commands: list[str],
    observations: list[tuple[Roller, int] | None],
    transport: SerialCommandTransport,
) -> None:
    """Send each pulse only after confirmation and record only completed deliveries."""
    for index, (roller, command) in enumerate(zip(rollers, commands)):
        print(f"Channel {index + 1}/{len(rollers)} — {roller.label}")
        while True:
            ready = input("Enter to pulse for 5 seconds, s to skip, or q to finish: ").strip().lower()
            if ready in ("", "s", "q"):
                break
        if ready == "q":
            return
        if ready == "s":
            continue

        started = time.monotonic()
        transport.send(command)
        delivery = transport.last_delivery_result
        if not delivery or delivery["status"] != "acknowledged" or delivery["failed_nodes"]:
            raise RuntimeError("Pulse delivery failed. The current channel was left unmeasured.")
        time.sleep(max(0.0, PULSE_SECONDS - (time.monotonic() - started)))

        observation = read_observation(roller, rollers)
        observations[index] = observation
        if observation is None:
            print("Unmeasured.")
        elif observation == (roller, roller.expected_sign):
            print("Matches the configured routing.")
        else:
            direction = "out" if roller.expected_sign > 0 else "in"
            print(f"Routing mismatch. Expected {direction} at roller {roller.roller_id}.")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-def", type=Path, default=ROOT / "config/tracker_maps/robot_def.json")
    parser.add_argument("--ticks", type=int, required=True, help="Positive velocity in ticks/second")
    parser.add_argument("--port", help="USB transmitter port. Omit for a command preview.")
    parser.add_argument("--baud", type=int, default=115200)
    parser.add_argument("--output", type=Path, help="New JSON results file for a live run.")
    parser.add_argument(
        "--serial-node-order",
        nargs="+",
        metavar="NODE",
        help="Override firmware slot order using control-node names, as in inference.",
    )
    args = parser.parse_args()
    if not 1 <= args.ticks <= MAX_TICKS:
        parser.error(f"--ticks must be between 1 and {MAX_TICKS}")
    if args.baud <= 0:
        parser.error("--baud must be positive")
    if args.port is not None and args.output is None:
        parser.error("--output is required with --port")

    try:
        graph = load_triangle_graph_definition(args.robot_def)
        rollers = rollers_in_order(graph, args.serial_node_order)
        order = [roller.control_node for roller in rollers]
        formatter = SerialVelocityCommandFormatter(
            order,
            max_velocity_ticks_per_second=MAX_TICKS,
            duration_seconds=PULSE_SECONDS,
            reversed_command_nodes=graph.reversed_command_nodes,
        )
        commands = [
            formatter.velocity_command(row)
            for row in np.eye(len(rollers)) * (args.ticks / MAX_TICKS)
        ]
        if args.port is None:
            for channel, (roller, command) in enumerate(zip(rollers, commands), start=1):
                print(f"Channel {channel} — {roller.label} — {command}")
            return 0

        output = args.output.expanduser()
        output.parent.mkdir(parents=True, exist_ok=True)
        observations: list[tuple[Roller, int] | None] = [None] * len(rollers)
        expected = [(roller, roller.expected_sign) for roller in rollers]
        with output.open("x", encoding="utf-8") as stream:
            try:
                transport = SerialCommandTransport(
                    args.port,
                    args.baud,
                    order,
                    ack_timeout_seconds=PULSE_SECONDS + 5,
                    startup_delay_seconds=2,
                )
                try:
                    print("Watch the tube between the moving roller and its triangle's passive node.")
                    print("Out means away from the roller. In means toward it. Ctrl-C stops the run.")
                    run_pulses(rollers, commands, observations, transport)
                finally:
                    try:
                        transport.emergency_stop(
                            formatter.emergency_stop_command(), reason="calibration exit"
                        )
                    finally:
                        transport.close()
            finally:
                json.dump(
                    {
                        "robot_definition_sha256": graph.sha256,
                        "pulse_seconds": PULSE_SECONDS,
                        "velocity_ticks_per_second": args.ticks,
                        "firmware_commands": commands,
                        "tube_rows": graph.actuator_edges,
                        "serial_columns": [asdict(roller) for roller in rollers],
                        "observed_matrix": build_matrix(len(graph.actuator_edges), observations),
                        "expected_matrix": build_matrix(len(graph.actuator_edges), expected),
                    },
                    stream,
                    indent=2,
                )
                stream.write("\n")
        print(f"Results saved to {output}")
        measured = sum(entry is not None for entry in observations)
        mismatches = sum(
            observed is not None and observed != configured
            for observed, configured in zip(observations, expected)
        )
        print(f"Measured {measured}/{len(rollers)} channels. Routing mismatches: {mismatches}.")
        return 0
    except (KeyboardInterrupt, EOFError):
        print("Stopped calibration.", file=sys.stderr)
        return 130
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"Calibration stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
