"""Invoke one RoboDojo ROS 2 Trigger service and print the resulting state."""

import argparse
import json

import rclpy
from rclpy.signals import SignalHandlerOptions
from std_srvs.srv import Trigger


def call(operation):
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("robodojo_command")
    try:
        client = node.create_client(Trigger, f"/robodojo/{operation}")
        if not client.wait_for_service(timeout_sec=5):
            raise RuntimeError(f"Unavailable ROS 2 service /robodojo/{operation}")
        future = client.call_async(Trigger.Request())
        rclpy.spin_until_future_complete(node, future, timeout_sec=45)
        if not future.done():
            raise RuntimeError("The ROS 2 service did not reply. Observe before retrying a motion.")
        reply = future.result()
        if not reply.success:
            raise RuntimeError(reply.message)
        return json.loads(reply.message)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation")
    args = parser.parse_args()
    try:
        state = call(args.operation)
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from None
    print(json.dumps(state, indent=2))


if __name__ == "__main__":
    main()
