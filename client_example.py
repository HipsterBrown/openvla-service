#!/usr/bin/env python3
"""
Example client for using the OpenVLA-OFT model deployed on Replicate
with live camera feeds and Viam robot control.

This script demonstrates:
1. Capturing images from cameras
2. Sending them to the Replicate model
3. Executing the predicted actions on a Viam robot
"""

import asyncio
import base64
import json
import io
import time
from typing import Optional, Tuple
import numpy as np
from PIL import Image
import replicate
from viam.robot.client import RobotClient
from viam.components.arm import Arm
from viam.components.gripper import Gripper
from viam.components.camera import Camera


class OpenVLAClient:
    def __init__(
        self,
        replicate_model: str,
        viam_robot_address: str,
        viam_robot_secret: str,
        arm_name: str = "my_arm",
        gripper_name: str = "my_gripper",
        third_person_camera: str = "third_person_cam",
        wrist_camera: str = "wrist_cam",
    ):
        self.replicate_model = replicate_model
        self.viam_robot_address = viam_robot_address
        self.viam_robot_secret = viam_robot_secret
        self.arm_name = arm_name
        self.gripper_name = gripper_name
        self.third_person_camera = third_person_camera
        self.wrist_camera = wrist_camera

        self.robot: Optional[RobotClient] = None
        self.arm: Optional[Arm] = None
        self.gripper: Optional[Gripper] = None
        self.tp_camera: Optional[Camera] = None
        self.wrist_cam: Optional[Camera] = None

    async def connect_robot(self):
        """Connect to the Viam robot"""
        print("Connecting to Viam robot...")

        opts = RobotClient.Options.with_api_key(
            api_key=self.viam_robot_secret,
            api_key_id="",  # Leave empty for machine API key
        )

        self.robot = await RobotClient.at_address(self.viam_robot_address, opts)

        # Get components
        self.arm = Arm.from_robot(self.robot, self.arm_name)
        self.gripper = Gripper.from_robot(self.robot, self.gripper_name)
        self.tp_camera = Camera.from_robot(self.robot, self.third_person_camera)
        self.wrist_cam = Camera.from_robot(self.robot, self.wrist_camera)

        print("Connected to robot successfully!")

    async def disconnect_robot(self):
        """Disconnect from the Viam robot"""
        if self.robot:
            await self.robot.close()
            print("Disconnected from robot")

    def image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    async def capture_images(self) -> Tuple[str, str]:
        """Capture images from both cameras and return as base64 strings"""
        print("Capturing images...")

        # Capture from third-person camera
        tp_image = await self.tp_camera.get_image()
        tp_pil = tp_image.convert("RGB")
        tp_base64 = self.image_to_base64(tp_pil)

        # Capture from wrist camera
        wrist_image = await self.wrist_cam.get_image()
        wrist_pil = wrist_image.convert("RGB")
        wrist_base64 = self.image_to_base64(wrist_pil)

        print(
            f"Captured images: TP={len(tp_base64)} bytes, Wrist={len(wrist_base64)} bytes"
        )
        return tp_base64, wrist_base64

    async def get_robot_state(self) -> dict:
        """Get current robot joint positions and gripper state"""
        try:
            # Get current joint positions
            joint_positions_proto = await self.arm.get_joint_positions()
            joint_positions = joint_positions_proto.values

            # Note: Gripper state detection is simplified
            # You may need to implement actual gripper state detection
            gripper_open = True  # Placeholder

            return {
                "joint_positions": list(joint_positions),
                "gripper_open": gripper_open,
            }
        except Exception as e:
            print(f"Error getting robot state: {e}")
            return {"joint_positions": [0.0] * 6, "gripper_open": True}

    async def predict_actions(
        self, task_instruction: str, use_4bit: bool = False, temperature: float = 0.1
    ) -> dict:
        """Get action predictions from the Replicate model"""
        print(f"Predicting actions for: '{task_instruction}'")

        # Capture current images
        tp_image, wrist_image = await self.capture_images()

        # Get current robot state
        robot_state = await self.get_robot_state()

        # Call Replicate model
        start_time = time.time()

        try:
            output = replicate.run(
                self.replicate_model,
                input={
                    "third_person_image": tp_image,
                    "wrist_image": wrist_image,
                    "task_instruction": task_instruction,
                    "proprioceptive_state": json.dumps(robot_state),
                    "use_4bit": use_4bit,
                    "temperature": temperature,
                },
            )

            inference_time = time.time() - start_time
            print(f"Inference completed in {inference_time:.2f}s")

            return output

        except Exception as e:
            print(f"Error during prediction: {e}")
            return {"success": False, "error": str(e)}

    async def execute_viam_commands(
        self, viam_commands: list, execute_delay: float = 0.5
    ):
        """Execute Viam commands on the robot"""
        print(f"Executing {len(viam_commands)} action commands...")

        for i, command in enumerate(viam_commands):
            print(f"Executing command {i + 1}/{len(viam_commands)}")

            try:
                # Execute arm command
                arm_cmd = command.get("arm", {})
                if arm_cmd.get("method") == "move_to_joint_positions":
                    positions = arm_cmd["parameters"]["positions"]
                    print(f"  Moving arm to positions: {positions}")
                    await self.arm.move_to_joint_positions(positions=positions)

                # Execute gripper command
                gripper_cmd = command.get("gripper", {})
                if gripper_cmd.get("method") == "open":
                    print("  Opening gripper")
                    await self.gripper.open()
                elif gripper_cmd.get("method") == "grab":
                    print("  Grabbing with gripper")
                    grabbed = await self.gripper.grab()
                    print(f"  Grabbed something: {grabbed}")

                # Wait between commands to allow robot to move
                if i < len(viam_commands) - 1:
                    await asyncio.sleep(execute_delay)

            except Exception as e:
                print(f"Error executing command {i + 1}: {e}")
                break

    async def run_task(
        self,
        task_instruction: str,
        execute_actions: bool = True,
        use_4bit: bool = False,
        temperature: float = 0.1,
    ):
        """Run a complete task: predict actions and optionally execute them"""
        print(f"\n{'=' * 60}")
        print(f"Running task: {task_instruction}")
        print(f"{'=' * 60}")

        # Get predictions
        result = await self.predict_actions(
            task_instruction=task_instruction,
            use_4bit=use_4bit,
            temperature=temperature,
        )

        if not result.get("success", False):
            print(f"Prediction failed: {result.get('error', 'Unknown error')}")
            return result

        print(f"Generated {result['action_chunk_size']} action steps")
        print(f"Raw actions shape: {np.array(result['raw_actions']).shape}")

        # Execute actions if requested
        if execute_actions and result.get("viam_commands"):
            confirm = input("Execute actions on robot? (y/N): ")
            if confirm.lower() == "y":
                await self.execute_viam_commands(result["viam_commands"])
            else:
                print("Skipping action execution")
        elif not execute_actions:
            print("Action execution disabled")

        return result


async def main():
    """Main example function"""

    # Configuration - Update these with your actual values
    REPLICATE_MODEL = "your-username/openvla-oft-service:latest"
    VIAM_ROBOT_ADDRESS = "your-robot.viam.cloud:443"  # From Viam app
    VIAM_ROBOT_SECRET = "your-robot-secret"  # From Viam app

    # Initialize client
    client = OpenVLAClient(
        replicate_model=REPLICATE_MODEL,
        viam_robot_address=VIAM_ROBOT_ADDRESS,
        viam_robot_secret=VIAM_ROBOT_SECRET,
        arm_name="my_arm",
        gripper_name="my_gripper",
        third_person_camera="third_person_cam",
        wrist_camera="wrist_cam",
    )

    try:
        # Connect to robot
        await client.connect_robot()

        # Example tasks
        tasks = [
            "Pick up the red block and place it in the blue container",
            "Grasp the cup and move it to the left side of the table",
            "Open the drawer and retrieve the tool inside",
        ]

        for i, task in enumerate(tasks):
            print(f"\n--- Task {i + 1} ---")
            result = await client.run_task(
                task_instruction=task,
                execute_actions=True,  # Set to False for prediction-only
                use_4bit=False,  # Set to True for faster/cheaper inference
                temperature=0.1,  # Lower = more deterministic actions
            )

            if result.get("success"):
                print("Task completed successfully!")
            else:
                print("Task failed!")

            # Wait between tasks
            if i < len(tasks) - 1:
                input("Press Enter to continue to next task...")

    except KeyboardInterrupt:
        print("\nStopping...")
    except Exception as e:
        print(f"Error: {e}")
    finally:
        # Disconnect from robot
        await client.disconnect_robot()


if __name__ == "__main__":
    # Set your Replicate API token
    # replicate.Client(api_token="your-replicate-api-token")

    asyncio.run(main())
