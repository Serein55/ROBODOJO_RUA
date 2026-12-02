"""Expose the live RoboDojo snapshot and bounded motions as ROS 2 services."""

import argparse
from functools import partial
import json
from pathlib import Path
import signal
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from rclpy.signals import SignalHandlerOptions
from sensor_msgs.msg import CompressedImage
from std_srvs.srv import Trigger

from robodojo_rua.bridge.ipc import request


OPERATIONS = ("observe",) + tuple(
    f"{side}_{command}"
    for side in ("left", "right")
    for command in ("j1p", "j1m", "j2p", "j2m", "open", "close")
)


class RoboDojoBridge(Node):
    def __init__(self, endpoint, frames):
        super().__init__("robodojo_bridge", namespace="robodojo")
        self.endpoint, self.frames = endpoint, frames
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.camera = self.create_publisher(CompressedImage, "cam_head/image/compressed", qos)
        self.motion_services = [
            self.create_service(Trigger, operation, partial(self.handle_operation, operation))
            for operation in OPERATIONS
        ]
        self.publish_frame(request(endpoint, "observe"))

    def publish_frame(self, state):
        image = CompressedImage()
        image.header.stamp = self.get_clock().now().to_msg()
        image.header.frame_id = "cam_head"
        image.format = "png"
        image.data = (self.frames / Path(state["frame"]).name).read_bytes()
        self.camera.publish(image)

    def handle_operation(self, operation, _request, response):
        try:
            state = request(self.endpoint, operation)
            self.publish_frame(state)
        except (RuntimeError, OSError, ValueError) as exc:
            response.success = False
            response.message = str(exc)
        else:
            response.success = True
            response.message = json.dumps(state)
        return response


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--socket", type=Path, required=True)
    parser.add_argument("--frames", type=Path, required=True)
    args = parser.parse_args()
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = None
    executor = SingleThreadedExecutor()
    try:
        node = RoboDojoBridge(args.socket, args.frames)
        executor.add_node(node)
        print("RoboDojo ROS 2 bridge ready", flush=True)
        while not stopping:
            executor.spin_once(timeout_sec=0.25)
    finally:
        executor.shutdown()
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
