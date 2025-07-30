#!/usr/bin/env python3
"""
Quick test runner - minimal version for immediate testing
"""

import replicate
import base64
import json
import io
from PIL import Image, ImageDraw


def create_test_image():
    """Create a simple test image"""
    img = Image.new("RGB", (320, 240), color="lightblue")
    draw = ImageDraw.Draw(img)

    # Draw simple table and object
    draw.rectangle([50, 180, 270, 220], fill="brown")  # table
    draw.rectangle([100, 160, 130, 180], fill="red")  # red block
    draw.rectangle([200, 165, 240, 180], fill="blue")  # blue container

    # Convert to base64
    buffer = io.BytesIO()
    img.save(buffer, format="JPEG")
    return base64.b64encode(buffer.getvalue()).decode()


def quick_test(model_name: str):
    """Run a single quick test"""
    print(f"Testing model: {model_name}")

    # Generate test data
    image_b64 = create_test_image()

    # Updated input format for openvla/openvla-7b
    test_input = {
        "image": image_b64,
        "instruction": "pick up the red block",
        "temperature": 0.1,
        "max_new_tokens": 128,
    }

    print("Sending request...")
    try:
        result = replicate.run(model_name, input=test_input)

        if result.get("success"):
            print("✅ SUCCESS!")
            print(f"Model: {result.get('model', 'unknown')}")
            print(f"Generated {result.get('action_chunk_size', 0)} actions")
            
            # Parse JSON string back to list
            raw_actions_json = result.get('raw_actions_json', '[]')
            try:
                raw_actions = json.loads(raw_actions_json)
                if raw_actions:
                    print(f"First action: {raw_actions[0]}")
                    if len(raw_actions) > 1:
                        print(f"Total actions generated: {len(raw_actions)}")
                else:
                    print("No actions generated")
            except json.JSONDecodeError:
                print("Error parsing actions JSON")
                
            print(f"Temperature used: {result.get('temperature', 'unknown')}")
            print(f"Quantization: {result.get('quantization', 'unknown')}")
            return True
        else:
            print(f"❌ FAILED: {result.get('error', 'Unknown error')}")
            return False

    except Exception as e:
        print(f"❌ ERROR: {e}")
        return False


def test_multiple_instructions(model_name: str):
    """Test with multiple different instructions"""
    instructions = [
        "pick up the red block",
        "move the red block to the blue container",
        "grasp the object",
        "place the block in the container"
    ]
    
    print(f"\n🧪 Testing multiple instructions with {model_name}")
    image_b64 = create_test_image()
    
    results = []
    for i, instruction in enumerate(instructions, 1):
        print(f"\n--- Test {i}/{len(instructions)}: '{instruction}' ---")
        
        test_input = {
            "image": image_b64,
            "instruction": instruction,
            "temperature": 0.1,
        }
        
        try:
            result = replicate.run(model_name, input=test_input)
            success = result.get("success", False)
            results.append(success)
            
            if success:
                action_count = result.get('action_chunk_size', 0)
                print(f"✅ Success - Generated {action_count} actions")
                print(f"Expected actions: {result.get('raw_actions')}")
            else:
                print(f"❌ Failed: {result.get('error', 'Unknown error')}")
                
        except Exception as e:
            print(f"❌ Error: {e}")
            results.append(False)
    
    success_rate = sum(results) / len(results) * 100
    print(f"\n📊 Success rate: {success_rate:.1f}% ({sum(results)}/{len(results)})")
    return success_rate > 50


if __name__ == "__main__":
    # Update this with your model name
    MODEL_NAME = "hipsterbrown/openvla-service:e58ab1d9ab1fda001958315c2c80f455472cd8d5320b26055c0d65fa03923d2b"

    if "your-username" in MODEL_NAME:
        print("Please update MODEL_NAME with your actual model!")
    else:
        print("🚀 Running basic test...")
        basic_success = quick_test(MODEL_NAME)
        
        if basic_success:
            print("\n🚀 Running extended tests...")
            extended_success = test_multiple_instructions(MODEL_NAME)
            final_result = "🎉 All tests passed!" if extended_success else "⚠️  Some tests failed"
        else:
            final_result = "💥 Basic test failed!"
            
        print(f"\n{final_result}")
