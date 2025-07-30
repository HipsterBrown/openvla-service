import base64
import io
import json
import numpy as np
from typing import List, Dict, Any, Optional

import torch
from PIL import Image
from cog import BasePredictor, BaseModel, Input


class Output(BaseModel):
    success: bool
    error: Optional[str]
    raw_actions_json: str  # JSON string containing the action arrays
    action_chunk_size: int
    model: str
    task_instruction: str
    num_images: int
    temperature: float
    quantization: str


class Predictor(BasePredictor):
    def setup(self):
        """Load the model into memory to make running multiple predictions efficient"""
        from transformers import AutoModelForVision2Seq, AutoProcessor

        # Model configuration - using standard OpenVLA
        model_name = "openvla/openvla-7b"

        print("Loading model and processor...")

        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            model_name, trust_remote_code=True
        )

        # Load model - using float16 to avoid dtype mismatches
        # If you need more memory savings, you can try:
        # load_in_8bit=True, but this can cause dtype issues
        self.model = AutoModelForVision2Seq.from_pretrained(
            model_name,
            device_map="auto",
            torch_dtype=torch.float16,
            trust_remote_code=True,
        )

        self.model.eval()
        print("Model loaded successfully!")

        # Standard OpenVLA action configuration
        self.action_dim = 7  # 6 DoF arm + 1 gripper
        self.chunk_size = 1  # OpenVLA typically predicts single actions

    def _decode_base64_image(self, base64_str: str) -> Image.Image:
        """Decode base64 string to PIL Image"""
        image_data = base64.b64decode(base64_str)
        image = Image.open(io.BytesIO(image_data)).convert("RGB")
        return image

    def _process_image_input(self, img_input: str) -> Image.Image:
        """Process single image input (base64 string or file path)"""
        if img_input.startswith("data:image") or len(img_input) > 1000:
            # Base64 encoded image
            if img_input.startswith("data:image"):
                # Remove data URL prefix
                base64_str = img_input.split(",", 1)[1]
            else:
                base64_str = img_input
            return self._decode_base64_image(base64_str)
        else:
            # File path
            return Image.open(img_input).convert("RGB")

    def _parse_action_output(self, output_text: str) -> List[List[float]]:
        """Parse model output text into action arrays"""
        try:
            # OpenVLA typically outputs actions in a structured format
            # This is a simplified parser - adjust based on actual output format
            actions = []

            # Look for numerical patterns in the output
            lines = output_text.strip().split("\n")
            for line in lines:
                # Try to extract numbers from each line
                numbers = []
                import re

                # Find all floating point numbers
                matches = re.findall(r"-?\d+\.?\d*", line)
                if matches:
                    try:
                        numbers = [float(x) for x in matches]
                        if len(numbers) == self.action_dim:
                            actions.append(numbers)
                    except ValueError:
                        continue

            # If no valid actions found, try parsing as JSON-like structure
            if not actions:
                try:
                    # Try to find JSON-like arrays in the text
                    import ast

                    for line in lines:
                        if "[" in line and "]" in line:
                            # Extract the array part
                            start = line.find("[")
                            end = line.rfind("]") + 1
                            array_str = line[start:end]
                            parsed = ast.literal_eval(array_str)
                            if (
                                isinstance(parsed, list)
                                and len(parsed) == self.action_dim
                            ):
                                actions.append([float(x) for x in parsed])
                except:
                    pass

            return actions if actions else [[0.0] * self.action_dim]

        except Exception as e:
            print(f"Error parsing actions: {e}")
            # Return zero action as fallback
            return [[0.0] * self.action_dim]

    def predict(
        self,
        image: str = Input(description="Base64-encoded camera image or file path"),
        instruction: str = Input(
            description="Natural language task instruction",
            default="pick up the object",
        ),
        temperature: float = Input(
            description="Sampling temperature for action generation",
            default=0.1,
            ge=0.0,
            le=1.0,
        ),
        max_new_tokens: int = Input(
            description="Maximum number of tokens to generate",
            default=128,
            ge=1,
            le=512,
        ),
    ) -> Output:
        """Run a single prediction on the model"""
        try:
            # Process image
            processed_image = self._process_image_input(image)

            # Create the input prompt for OpenVLA
            # Standard format: "What action should the robot take to {instruction}?"
            input_text = f"What action should the robot take to {instruction}?"

            # Process inputs with the processor
            inputs = self.processor(
                text=input_text, images=processed_image, return_tensors="pt"
            )

            # Move to GPU and ensure correct dtype for all tensor inputs
            if torch.cuda.is_available():
                device_inputs = {}
                for k, v in inputs.items():
                    if isinstance(v, torch.Tensor):
                        if v.dtype.is_floating_point:
                            device_inputs[k] = v.cuda().to(torch.float16)
                        else:
                            device_inputs[k] = v.cuda()
                    else:
                        device_inputs[k] = v
                inputs = device_inputs

            # Generate actions
            with torch.no_grad():
                outputs = self.model.generate(
                    **inputs,
                    max_new_tokens=max_new_tokens,
                    temperature=temperature,
                    do_sample=temperature > 0,
                    pad_token_id=self.processor.tokenizer.eos_token_id,
                )

            # Decode the generated tokens
            generated_tokens = outputs[0][inputs["input_ids"].shape[1] :]
            decoded_text = self.processor.tokenizer.decode(
                generated_tokens, skip_special_tokens=True
            )

            print(f"Generated text: {decoded_text}")

            # Parse actions from the decoded text
            parsed_actions = self._parse_action_output(decoded_text)

            return Output(
                success=True,
                error=None,
                raw_actions_json=json.dumps(parsed_actions),
                action_chunk_size=len(parsed_actions),
                model="openvla/openvla-7b",
                task_instruction=instruction,
                num_images=1,
                temperature=temperature,
                quantization="float16",
            )

        except Exception as e:
            return Output(
                success=False,
                error=str(e),
                raw_actions_json="[]",
                action_chunk_size=0,
                model="openvla/openvla-7b",
                task_instruction=instruction,
                num_images=0,
                temperature=temperature,
                quantization="float16",
            )
