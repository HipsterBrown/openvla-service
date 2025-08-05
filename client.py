#!/usr/bin/env python3
"""
OpenVLA Client for Viam Robot Control

This script demonstrates:
1. Capturing images from a Viam camera
2. Calling OpenVLA inference service via Replicate
3. Converting 7D OpenVLA actions to Viam robot commands
4. Executing end-effector pose movements on a Viam robot
"""

import json_numpy

json_numpy.patch()

import asyncio
import base64
import json
import io
import os
import time
from typing import Optional, Dict, Any
import numpy as np
from PIL import Image
import replicate
from viam.robot.client import RobotClient
from viam.components.arm import Arm
from viam.components.gripper import Gripper
from viam.components.camera import Camera
from viam.media.utils.pil import viam_to_pil_image
from viam.proto.common import Pose


class OpenVLAClient:
    def __init__(
        self,
        replicate_model: str,
        viam_robot_address: str,
        viam_robot_api_key: str,
        viam_robot_api_key_id: str,
        arm_name: str = "arm-1",
        gripper_name: str = "gripper-1",
        camera_name: str = "camera-1",
    ):
        self.replicate_model = replicate_model
        self.viam_robot_address = viam_robot_address
        self.viam_robot_api_key = viam_robot_api_key
        self.viam_robot_api_key_id = viam_robot_api_key_id
        self.arm_name = arm_name
        self.gripper_name = gripper_name
        self.camera_name = camera_name

        # Robot components
        self.robot: Optional[RobotClient] = None
        self.arm: Optional[Arm] = None
        self.gripper: Optional[Gripper] = None
        self.camera: Optional[Camera] = None

        # OpenVLA action configuration
        self.action_dim = 7  # [Δx, Δy, Δz, Δo_x, Δo_y, Δo_z, ΔGrip]

    async def connect_robot(self):
        """Connect to the Viam robot"""
        print("Connecting to Viam robot...")

        opts = RobotClient.Options.with_api_key(
            api_key=self.viam_robot_api_key,
            api_key_id=self.viam_robot_api_key_id,
        )

        self.robot = await RobotClient.at_address(self.viam_robot_address, opts)

        # Get components
        self.arm = Arm.from_robot(self.robot, self.arm_name)
        self.gripper = Gripper.from_robot(self.robot, self.gripper_name)
        self.camera = Camera.from_robot(self.robot, self.camera_name)

        print("✅ Connected to robot successfully!")

    async def disconnect_robot(self):
        """Disconnect from the Viam robot"""
        if self.robot:
            await self.robot.close()
            print("🔌 Disconnected from robot")

    def image_to_base64(self, image: Image.Image) -> str:
        """Convert PIL Image to base64 string"""
        buffer = io.BytesIO()
        image.save(buffer, format="JPEG", quality=85)
        buffer.seek(0)
        return base64.b64encode(buffer.read()).decode("utf-8")

    async def capture_image(self) -> str:
        """Capture image from camera and return as base64 string"""
        print("📸 Capturing image from camera...")

        # Capture from Viam camera
        viam_image = await self.camera.get_image()
        pil_image = viam_to_pil_image(viam_image)
        base64_image = self.image_to_base64(pil_image)

        print(f"✅ Captured image: {len(base64_image)} bytes")
        return base64_image

    async def call_openvla_inference(
        self,
        image_b64: str,
        instruction: str,
        temperature: float = 0.1,
        max_new_tokens: int = 128,
    ) -> Dict[str, Any]:
        """Call OpenVLA inference service via Replicate"""
        print(f"🤖 Calling OpenVLA for: '{instruction}'")

        start_time = time.time()

        try:
            output = replicate.run(
                self.replicate_model,
                input={
                    "image": image_b64,
                    "instruction": instruction,
                    "temperature": temperature,
                    "max_new_tokens": max_new_tokens,
                },
            )

            inference_time = time.time() - start_time
            print(f"⚡ Inference completed in {inference_time:.2f}s")

            return output

        except Exception as e:
            print(f"❌ Error during inference: {e}")
            return {"success": False, "error": str(e)}

    def parse_openvla_action(self, output: Dict[str, Any]) -> Optional[np.ndarray]:
        """Parse OpenVLA output to extract 7D action array"""
        if not output.get("success"):
            print(f"❌ Inference failed: {output.get('error', 'Unknown error')}")
            return None

        try:
            # Parse the JSON string containing the action
            raw_actions_json = output.get("raw_actions_json", "[]")
            action = json_numpy.loads(raw_actions_json)

            # json_numpy.loads returns a numpy array directly
            if not isinstance(action, np.ndarray):
                print(f"❌ Expected numpy array, got {type(action)}")
                return None

            # Ensure it's float32 for consistency
            action = action.astype(np.float32)

            # Validate action dimensions
            if action.shape != (7,):
                print(f"❌ Invalid action shape: {action.shape}, expected (7,)")
                return None

            print(f"✅ Parsed action: {action}")
            print(
                f"  Position Δ [m]: [{action[0]:.4f}, {action[1]:.4f}, {action[2]:.4f}] - WILL BE USED"
            )
            print(
                f"  Orientation Δ [rad]: [{action[3]:.4f}, {action[4]:.4f}, {action[5]:.4f}] - IGNORED"
            )
            print(f"  Gripper: {action[6]:.4f} - WILL BE USED")

            return action

        except Exception as e:
            print(f"❌ Error parsing action: {e}")
            return None

    async def action_to_viam_pose(self, action: np.ndarray) -> Dict[str, Any]:
        """Convert 7D OpenVLA action to Viam pose command"""
        # OpenVLA action format: [Δx, Δy, Δz, Δo_x, Δo_y, Δo_z, ΔGrip]
        position_delta = action[:3]  # Position deltas in meters
        # orientation_delta = action[3:6]  # Orientation deltas in axis-angle (radians) - DISABLED
        gripper_action = float(action[6])  # Gripper action (0-1)

        # Apply safety limits to prevent dangerous movements
        max_position_delta = 0.20  # Reduced to 20cm max movement per step
        # max_orientation_delta = np.pi / 12  # 15 degrees max rotation per step - DISABLED

        # Clip position deltas
        position_delta = np.clip(
            position_delta, -max_position_delta, max_position_delta
        )
        print(
            f"🛡️ Applied position deltas (clipped to ±{max_position_delta * 1000:.0f}mm): [{position_delta[0] * 1000:.1f}, {position_delta[1] * 1000:.1f}, {position_delta[2] * 1000:.1f}]mm"
        )

        # ORIENTATION CONTROL DISABLED - keeping logic for future reference
        # # Clip orientation deltas
        # orientation_magnitude = np.linalg.norm(orientation_delta)
        # if orientation_magnitude > max_orientation_delta:
        #     orientation_delta = orientation_delta * (max_orientation_delta / orientation_magnitude)

        # Get current end-effector pose
        try:
            current_pose = await self.arm.get_end_position()
            print(
                f"📍 Current pose: x={current_pose.x:.1f}, y={current_pose.y:.1f}, z={current_pose.z:.1f}mm"
            )
        except Exception as e:
            print(f"⚠️ Could not get current pose: {e}")
            # Use a safe default pose if we can't get current position
            current_pose = Pose(x=0, y=0, z=300, o_x=0, o_y=0, o_z=1, theta=0)

        # Calculate target position (convert meters to millimeters for Viam)
        target_x = current_pose.x + position_delta[0] * 1000
        target_y = current_pose.y + position_delta[1] * 1000
        target_z = current_pose.z + position_delta[2] * 1000

        # KEEP CURRENT ORIENTATION (no changes to orientation)
        target_o_x = current_pose.o_x
        target_o_y = current_pose.o_y
        target_o_z = current_pose.o_z
        target_theta = current_pose.theta

        # ORIENTATION CALCULATION DISABLED - keeping logic for future reference
        # # Calculate target orientation (axis-angle to Viam format)
        # angle_delta = np.linalg.norm(orientation_delta)
        # if angle_delta > 1e-6:
        #     axis_delta = orientation_delta / angle_delta
        #     # Convert radians to degrees
        #     angle_delta_degrees = np.degrees(angle_delta)
        # else:
        #     axis_delta = np.array([0, 0, 1])  # Default to Z-axis
        #     angle_delta_degrees = 0
        #
        # # Apply orientation deltas (simplified - adds to current orientation)
        # target_o_x = current_pose.o_x + axis_delta[0] * angle_delta_degrees * 0.01
        # target_o_y = current_pose.o_y + axis_delta[1] * angle_delta_degrees * 0.01
        # target_o_z = current_pose.o_z + axis_delta[2] * angle_delta_degrees * 0.01
        # target_theta = current_pose.theta + angle_delta_degrees
        #
        # # Normalize orientation vector to maintain unit length
        # orientation_norm = np.sqrt(target_o_x**2 + target_o_y**2 + target_o_z**2)
        # if orientation_norm > 1e-6:
        #     target_o_x /= orientation_norm
        #     target_o_y /= orientation_norm
        #     target_o_z /= orientation_norm
        # else:
        #     target_o_x, target_o_y, target_o_z = 0, 0, 1

        # Create target pose (position changes only)
        target_pose = Pose(
            x=target_x,
            y=target_y,
            z=target_z,
            o_x=target_o_x,
            o_y=target_o_y,
            o_z=target_o_z,
            theta=target_theta,
        )

        # Determine gripper action
        gripper_open = gripper_action > 0.5

        return {
            "pose": target_pose,
            "gripper_action": "open" if gripper_open else "grab",
            "gripper_value": gripper_action,
        }

    async def execute_action(self, action: np.ndarray, dry_run: bool = False):
        """Execute OpenVLA action on the robot"""
        print(f"🎯 Executing action: {action}")

        try:
            # Convert action to Viam commands
            viam_command = await self.action_to_viam_pose(action)
            target_pose = viam_command["pose"]
            gripper_action = viam_command["gripper_action"]

            if dry_run:
                print("🏃‍♂️ DRY RUN - Would execute:")
                print(
                    f"  Move to: x={target_pose.x:.1f}, y={target_pose.y:.1f}, z={target_pose.z:.1f}mm"
                )
                print(f"  Orientation: UNCHANGED (orientation control disabled)")
                print(f"  Gripper: {gripper_action}")
                return

            # Execute arm movement
            print("🦾 Moving arm to target pose...")
            print(
                f"  Target: x={target_pose.x:.1f}, y={target_pose.y:.1f}, z={target_pose.z:.1f}mm"
            )
            print("  Orientation: UNCHANGED (keeping current orientation)")

            try:
                await self.arm.move_to_position(pose=target_pose)
                print("✅ Arm movement completed")
            except Exception as arm_error:
                # Check if it's an IK/reachability error
                error_str = str(arm_error).lower()
                if any(
                    keyword in error_str
                    for keyword in ["ik solutions", "unreachable", "inverse kinematics"]
                ):
                    print(
                        f"⚠️ Target position unreachable (IK failed): {target_pose.x:.1f}, {target_pose.y:.1f}, {target_pose.z:.1f}mm"
                    )
                    print("   This is normal - robot workspace limits reached")
                    print("   Skipping arm movement, continuing with gripper action...")
                else:
                    # Re-raise if it's a different type of error
                    raise arm_error

            # Execute gripper action (even if arm movement failed)
            try:
                if gripper_action == "open":
                    print("✋ Opening gripper")
                    await self.gripper.open()
                elif gripper_action == "grab":
                    print("🤏 Closing gripper")
                    success = await self.gripper.grab()
                    print(f"  Grabbed: {success}")

                print("✅ Gripper action completed")
            except Exception as gripper_error:
                print(f"⚠️ Gripper action failed: {gripper_error}")

            print("✅ Action execution completed (with any applicable skips)")

        except Exception as e:
            print(f"❌ Error executing action: {e}")
            raise

    async def run_single_prediction(
        self, instruction: str, execute: bool = True, dry_run: bool = False
    ) -> bool:
        """Run a single prediction and execution cycle"""
        print(f"\n{'=' * 60}")
        print(f"🚀 Task: {instruction}")
        print(f"{'=' * 60}")

        try:
            # Step 1: Capture image
            image_b64 = await self.capture_image()

            # Step 2: Call OpenVLA inference
            output = await self.call_openvla_inference(image_b64, instruction)

            # Step 3: Parse action
            action = self.parse_openvla_action(output)
            if action is None:
                return False

            # Step 4: Execute action
            if execute:
                if not dry_run:
                    confirm = input("🤔 Execute this action on the robot? (y/N): ")
                    if confirm.lower() != "y":
                        print("⏸️ Execution cancelled by user")
                        return True

                await self.execute_action(action, dry_run=dry_run)
            else:
                print("⏸️ Execution disabled")

            return True

        except Exception as e:
            print(f"❌ Error in prediction cycle: {e}")
            return False

    async def run_continuous_control(self, instruction: str, max_steps: int = 10):
        """Run continuous control loop with auto-execution after first approval"""
        print(f"\n🔄 Starting continuous control for: '{instruction}'")
        print(f"📊 Max steps: {max_steps}")
        print(
            f"⚠️ SAFETY: Only first action requires approval, subsequent actions auto-execute!"
        )
        print(f"🛑 Use your physical emergency stop if needed!")

        first_action = True
        successful_steps = 0
        failed_steps = 0

        for step in range(max_steps):
            print(f"\n--- Step {step + 1}/{max_steps} ---")

            try:
                # Step 1: Capture image
                image_b64 = await self.capture_image()

                # Step 2: Call OpenVLA inference
                output = await self.call_openvla_inference(image_b64, instruction)

                # Step 3: Parse action
                action = self.parse_openvla_action(output)
                if action is None:
                    print("❌ Failed to parse action, skipping this step")
                    failed_steps += 1
                    continue

                # Step 4: Execute action with approval logic
                if first_action:
                    # First action - require approval
                    confirm = input(
                        "🤔 Execute FIRST action? Subsequent actions will auto-execute! (y/N): "
                    )
                    if confirm.lower() != "y":
                        print("⏸️ First action cancelled - stopping continuous control")
                        break

                    print(
                        "✅ First action approved - subsequent actions will auto-execute"
                    )
                    first_action = False
                else:
                    # Subsequent actions - auto-execute
                    print("🤖 Auto-executing action (use physical e-stop if needed)")

                # Execute the action with error handling
                try:
                    await self.execute_action(action, dry_run=False)
                    successful_steps += 1
                    print(f"✅ Step {step + 1} completed successfully")
                except Exception as exec_error:
                    failed_steps += 1
                    error_str = str(exec_error).lower()

                    if any(
                        keyword in error_str
                        for keyword in [
                            "ik solutions",
                            "unreachable",
                            "inverse kinematics",
                        ]
                    ):
                        print(
                            f"⚠️ Step {step + 1}: Target unreachable (IK failed) - continuing..."
                        )
                        print(f"   This is normal when robot reaches workspace limits")
                    else:
                        print(f"⚠️ Step {step + 1}: Execution error - {exec_error}")
                        print(f"   Continuing with next step...")

                # Small delay between steps
                await asyncio.sleep(1.0)

                # Quick status check (non-blocking)
                print(
                    f"💡 Progress: {successful_steps} successful, {failed_steps} failed/skipped"
                )
                print("💡 Press Ctrl+C to stop, or use physical e-stop for emergency")

            except KeyboardInterrupt:
                print("\n🛑 Interrupted by user")
                break
            except Exception as e:
                print(f"⚠️ Unexpected error in step {step + 1}: {e}")
                print("   Continuing with next step...")
                failed_steps += 1
                continue

        print("\n🏁 Continuous control completed")
        print(
            f"📊 Final stats: {successful_steps} successful, {failed_steps} failed/skipped out of {step + 1} attempts"
        )


async def main():
    """Main execution function"""
    REPLICATE_MODEL = os.getenv("MODEL_NAME", "")
    VIAM_ROBOT_ADDRESS = os.getenv("VIAM_ADDRESS", "")
    VIAM_ROBOT_API_KEY = os.getenv("VIAM_API_KEY", "")
    VIAM_ROBOT_API_KEY_ID = os.getenv("VIAM_API_KEY_ID", "")

    # Component names - Update with your robot's component names
    ARM_NAME = "myArm"
    GRIPPER_NAME = "xArmGripper"
    CAMERA_NAME = "profile-cam"

    # Validate environment variables
    if not all([VIAM_ROBOT_ADDRESS, VIAM_ROBOT_API_KEY, VIAM_ROBOT_API_KEY_ID]):
        print("❌ Missing required environment variables:")
        print("  VIAM_ADDRESS, VIAM_API_KEY, VIAM_API_KEY_ID")
        print("\nSet them with:")
        print("  export VIAM_ADDRESS='your-robot.viam.cloud:443'")
        print("  export VIAM_API_KEY='your-api-key'")
        print("  export VIAM_API_KEY_ID='your-api-key-id'")
        return

    if not os.getenv("REPLICATE_API_TOKEN"):
        print("⚠️ Warning: REPLICATE_API_TOKEN not set")
        print("Set it with: export REPLICATE_API_TOKEN='your-token'")

    # Initialize client
    client = OpenVLAClient(
        replicate_model=REPLICATE_MODEL,
        viam_robot_address=VIAM_ROBOT_ADDRESS,
        viam_robot_api_key=VIAM_ROBOT_API_KEY,
        viam_robot_api_key_id=VIAM_ROBOT_API_KEY_ID,
        arm_name=ARM_NAME,
        gripper_name=GRIPPER_NAME,
        camera_name=CAMERA_NAME,
    )

    try:
        # Connect to robot
        await client.connect_robot()

        # Choose execution mode
        print("\n🎮 Choose execution mode:")
        print("1. Single prediction (test mode)")
        print("2. Single prediction (real execution)")
        print("3. Continuous control")

        mode = input("Enter choice (1-3): ").strip()

        if mode == "1":
            # Test mode - single prediction with dry run
            instruction = input("Enter task instruction: ").strip()
            await client.run_single_prediction(instruction, execute=True, dry_run=True)

        elif mode == "2":
            # Real execution - single prediction
            instruction = input("Enter task instruction: ").strip()
            await client.run_single_prediction(instruction, execute=True, dry_run=False)

        elif mode == "3":
            # Continuous control
            instruction = input("Enter task instruction: ").strip()
            max_steps = int(input("Max steps (default 10): ") or "10")
            await client.run_continuous_control(instruction, max_steps)

        else:
            print("❌ Invalid choice")

    except KeyboardInterrupt:
        print("\n🛑 Interrupted by user")
    except Exception as e:
        print(f"❌ Error: {e}")
    finally:
        # Always disconnect
        await client.disconnect_robot()


if __name__ == "__main__":
    print("🤖 OpenVLA + Viam Robot Client")
    print("================================")
    asyncio.run(main())
