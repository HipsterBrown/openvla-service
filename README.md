# OpenVLA-OFT Deployment on Replicate

This repository contains the deployment configuration for the `moojink/openvla-7b-oft-finetuned-libero-spatial` Vision-Language-Action model on Replicate using Cog.

## Overview

OpenVLA-OFT is an optimized Vision-Language-Action model that processes images and natural language instructions to generate robot actions. This deployment provides:

- **Minimal dependencies**: Uses `transformers` AutoClasses instead of the full openvla-oft codebase
- **Quantization support**: 8-bit quantization by default, optional 4-bit for cost reduction
- **Viam integration**: Outputs actions compatible with Viam's Arm and Gripper APIs
- **Efficient image handling**: Supports base64-encoded images for live camera feeds

## Prerequisites

1. **Replicate Account**: Sign up at [replicate.com](https://replicate.com)
2. **Docker**: Install Docker on your local machine
3. **Cog**: Install the Cog CLI tool

## Installation

### Install Cog

```bash
sudo curl -o /usr/local/bin/cog -L https://github.com/replicate/cog/releases/latest/download/cog_`uname -s`_`uname -m`
sudo chmod +x /usr/local/bin/cog
```

### Authenticate with Replicate

```bash
cog login
```

## Deployment Steps

### 1. Create Model on Replicate

1. Go to [replicate.com/create](https://replicate.com/create)
2. Set model name (e.g., `your-username/openvla-oft-service`)
3. Choose "Private" for initial testing
4. Select a GPU-enabled hardware option (recommend starting with Nvidia T4)

### 2. Build and Push

```bash
# Clone this repository
git clone <your-repo-url>
cd openvla-oft-replicate

# Test locally (optional)
cog predict -i third_person_image=@test_image1.jpg -i wrist_image=@test_image2.jpg -i task_instruction="pick up the red block"

# Push to Replicate
cog push r8.im/your-username/openvla-oft-service
```

## API Usage

### Input Format

The model accepts the following inputs:

- **third_person_image**: Base64-encoded image or file path
- **wrist_image**: Base64-encoded image or file path  
- **task_instruction**: Natural language task description
- **proprioceptive_state**: JSON string with current robot state
- **use_4bit**: Boolean for 4-bit quantization (default: false)
- **temperature**: Sampling temperature (default: 0.1)
- **max_new_tokens**: Maximum action tokens to generate (default: 256)

### Example API Call (Python)

```python
import replicate
import base64
import json

# Encode images to base64
def encode_image(image_path):
    with open(image_path, "rb") as image_file:
        return base64.b64encode(image_file.read()).decode('utf-8')

# Prepare inputs
third_person_img = encode_image("camera1.jpg")
wrist_img = encode_image("camera2.jpg")

proprioceptive_state = {
    "joint_positions": [0.1, -0.5, 0.3, 0.0, 0.2, -0.1],
    "gripper_open": True
}

# Run prediction
output = replicate.run(
    "your-username/openvla-oft-service:latest",
    input={
        "third_person_image": third_person_img,
        "wrist_image": wrist_img,
        "task_instruction": "Pick up the red block and place it in the blue container",
        "proprioceptive_state": json.dumps(proprioceptive_state),
        "temperature": 0.1
    }
)

print("Success:", output["success"])
print("Raw actions:", output["raw_actions"])
print("Viam commands:", output["viam_commands"])
```

### Output Format

The model returns a JSON object with:

```json
{
  "success": true,
  "raw_actions": [[0.1, -0.2, 0.3, 0.0, 0.1, -0.1, 0.8], ...],
  "viam_commands": [
    {
      "timestep": 0,
      "arm": {
        "type": "arm",
        "method": "move_to_joint_positions", 
        "parameters": {"positions": [0.1, -0.2, 0.3, 0.0, 0.1, -0.1]}
      },
      "gripper": {
        "type": "gripper",
        "method": "open",
        "parameters": {}
      }
    }
  ],
  "action_chunk_size": 8,
  "decoded_text": "0.1,-0.2,0.3,0.0,0.1,-0.1,0.8\n...",
  "metadata": {...}
}
```

## Integration with Viam

The output `viam_commands` can be directly executed using Viam's Python SDK:

```python
from viam.components.arm import Arm
from viam.components.gripper import Gripper

# Assuming you have a connected Viam robot
my_arm = Arm.from_robot(robot=robot, name="my_arm")
my_gripper = Gripper.from_robot(robot=robot, name="my_gripper") 

# Execute the predicted actions
for command in output["viam_commands"]:
    # Execute arm command
    if command["arm"]["method"] == "move_to_joint_positions":
        positions = command["arm"]["parameters"]["positions"]
        await my_arm.move_to_joint_positions(positions=positions)
    
    # Execute gripper command
    if command["gripper"]["method"] == "open":
        await my_gripper.open()
    elif command["gripper"]["method"] == "grab":
        grabbed = await my_gripper.grab()
```

## Cost Optimization

- **8-bit quantization**: Enabled by default, reduces memory usage ~50%
- **4-bit quantization**: Use `use_4bit=true` for further cost reduction
- **GPU selection**: Start with T4, upgrade to A10G/A100 only if needed
- **Batch processing**: Process multiple timesteps in one call when possible

## Troubleshooting

### Common Issues

1. **Out of memory**: Enable 4-bit quantization or use larger GPU
2. **Slow inference**: Check if quantization is enabled
3. **Action parsing errors**: Check the model's output format in `decoded_text`
4. **Image encoding issues**: Ensure base64 strings don't include data URL prefixes

### Testing Locally

```bash
# Test with sample images
cog predict \
  -i third_person_image=@sample_images/third_person.jpg \
  -i wrist_image=@sample_images/wrist.jpg \
  -i task_instruction="pick up the blue cube" \
  -i proprioceptive_state='{"joint_positions": [0,0,0,0,0,0], "gripper_open": true}'
```

## Performance Metrics

Expected performance on different hardware:

- **Nvidia T4**: ~3-5 seconds per prediction
- **Nvidia A10G**: ~1-2 seconds per prediction  
- **Nvidia A100**: ~0.5-1 seconds per prediction

## Limitations

- Currently supports LIBERO-Spatial task format
- Action parsing may need adjustment based on model output format
- Proprioceptive input format is simplified
- No support for multiple robot embodiments yet

## Next Steps

1. Test with your specific robot setup
2. Fine-tune action parsing for your robot's joint limits
3. Add error handling for network issues
4. Implement action smoothing for better robot control
5. Consider deploying to production hardware

## Resources

- [OpenVLA-OFT Paper](https://arxiv.org/abs/2502.19645)
- [Replicate Documentation](https://replicate.com/docs)
- [Viam Python SDK](https://python.viam.dev/)
- [Cog Documentation](https://cog.run/)
