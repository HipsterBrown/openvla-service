# OpenVLA Integration with Viam

This repository contains the deployment configuration for the `openvla/openvla-7b` Vision-Language-Action model on Replicate using Cog.
As well as a `client.py` integration script for connecting a Viam machine controlling a webcam and uFactory xArm6 with a standard gripper to OpenVLA for preidcting actions based on natural language tasks.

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
4. **Python environment**: Create a virtual environment with `uv` or `python -m venv`

## Installation

### Install Cog

```bash
brew install cog
```

### Authenticate with Replicate

```bash
cog login
```

## Deployment Steps

### 1. Create Model on Replicate

1. Go to [replicate.com/create](https://replicate.com/create)
2. Set model name (e.g., `your-username/openvla-service`)
3. Choose "Private" for initial testing
4. Select a GPU-enabled hardware option (recommend starting with Nvidia L40S)

### 2. Build and Push

```bash
# Clone this repository
git clone https://github.com/hipsterbrown/openvla-service
cd openvla-service

# Push to Replicate
cog push r8.im/your-username/openvla-service
```

## API Usage

### Input Format

The model accepts the following inputs:

- **image**: Base64-encoded image or file path
- **instruction**: Natural language task description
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
img = encode_image("camera1.jpg")

# Run prediction
output = replicate.run(
    "your-username/openvla-service:latest",
    input={
        "image": img,
        "instruction": "Pick up the red block and place it in the blue container",
        "temperature": 0.1
    }
)

print("Success:", output["success"])
print("Raw actions:", output["raw_actions_json"])
```

### Output Format

The model returns a JSON object with:

```json
{
  "success": true,
  "raw_actions_json": "<numpy encoded JSON string>",
  "action_chunk_size": 8
}
```

## Integration with Viam

See `client.py` for an example of how to map the raw actions JSON to Viam arm and gripper controls.

## Next Steps

1. Test with your specific robot setup
2. Fine-tune action parsing for your robot's joint limits
3. Add error handling for network issues
4. Implement action smoothing for better robot control
5. Consider deploying to production hardware

## Resources

- [Viam Python SDK](https://python.viam.dev/)
- [OpenVLA](https://openvla.github.io/)
- [Replicate Documentation](https://replicate.com/docs)
- [Cog Documentation](https://cog.run/)
