import json_numpy

json_numpy.patch()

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
            torch_dtype=torch.bfloat16,
            trust_remote_code=True,
            low_cpu_mem_usage=True,
        ).to("cuda:0")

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
            input_text = (
                f"In: What action should the robot take to {instruction.lower()}?\nOut:"
            )

            # Process inputs with the processor
            inputs = self.processor(input_text, processed_image).to(
                "cuda:0", dtype=torch.bfloat16
            )
            action = self.model.predict_action(
                **inputs, unnorm_key="bridge_orig", do_sample=False
            )

            return Output(
                success=True,
                error=None,
                raw_actions_json=json_numpy.dumps(action),
                action_chunk_size=len(action),
                model="openvla/openvla-7b",
                task_instruction=instruction,
                num_images=1,
                temperature=temperature,
                quantization="bfloat16",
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
                quantization="bfloat16",
            )
