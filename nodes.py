import gc
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from modelscope import AutoModelForMultimodalLM, AutoProcessor

import folder_paths
from comfy.utils import ProgressBar

NODE_DIR = Path(__file__).parent

MODEL_NAME = "gemma-4-12b-it"
VISION_TOKEN_BUDGETS = [70, 140, 280, 560, 1120]

# Singleton to hold the loaded model across node invocations
_loaded_model = None
_loaded_processor = None
_loaded_signature = None


def get_model_path():
    return os.path.join(folder_paths.models_dir, "LLM", MODEL_NAME)


def load_model(keep_loaded):
    global _loaded_model, _loaded_processor, _loaded_signature
    sig = MODEL_NAME
    if keep_loaded and _loaded_model is not None and _loaded_signature == sig:
        return _loaded_model, _loaded_processor

    if _loaded_model is not None:
        clear_model()

    model_path = get_model_path()
    print(f"[Gemma4] Loading model from {model_path}")

    _loaded_processor = AutoProcessor.from_pretrained(model_path)
    _loaded_model = AutoModelForMultimodalLM.from_pretrained(
        model_path,
        dtype="auto",
        device_map="auto",
    ).eval()
    _loaded_signature = sig
    print("[Gemma4] Model loaded successfully")
    return _loaded_model, _loaded_processor


def clear_model():
    global _loaded_model, _loaded_processor, _loaded_signature
    if _loaded_model is not None:
        try:
            _loaded_model.cpu()
        except Exception:
            pass
        _loaded_model = None
    _loaded_processor = None
    _loaded_signature = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()


def tensor_to_pil(tensor):
    if tensor is None:
        return None
    if tensor.dim() == 4:
        tensor = tensor[0]
    arr = (tensor.cpu().numpy() * 255).clip(0, 255).astype(np.uint8)
    return Image.fromarray(arr)


@torch.no_grad()
def run_inference(model, processor, prompt, prompt_text, image=None, video_frames=None,
                   max_tokens=1024, temperature=1.0, top_p=0.95, top_k=64,
                   enable_thinking=False, vision_token_budget=280):
    messages = []

    if prompt and prompt.strip():
        messages.append({"role": "system", "content": prompt.strip()})

    has_media = image is not None or video_frames is not None

    if has_media:
        user_content = []
        # Images before text (Gemma 4 best practice)
        if image is not None:
            user_content.append({"type": "image", "url": tensor_to_pil(image)})
        if video_frames is not None:
            user_content.append({"type": "video", "video": [tensor_to_pil(f) for f in video_frames]})
        user_content.append({"type": "text", "text": prompt_text})
        messages.append({"role": "user", "content": user_content})
    else:
        # Text-only: use plain string content
        messages.append({"role": "user", "content": prompt_text})

    # Update processor vision token budget
    if hasattr(processor, 'image_processor') and hasattr(processor.image_processor, 'max_soft_tokens'):
        processor.image_processor.max_soft_tokens = vision_token_budget

    # Adjust video processor num_frames to match actual frames
    if video_frames is not None and hasattr(processor, 'video_processor'):
        num_actual = video_frames.shape[0] if video_frames.dim() == 4 else 1
        processor.video_processor.num_frames = num_actual
        processor.video_processor.do_sample_frames = False

    inputs = processor.apply_chat_template(
        messages,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
        add_generation_prompt=True,
        enable_thinking=enable_thinking,
    ).to(model.device)
    input_len = inputs["input_ids"].shape[-1]

    outputs = model.generate(
        **inputs,
        max_new_tokens=max_tokens,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
    )
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    raw = processor.decode(outputs[0][input_len:], skip_special_tokens=False)

    parsed = processor.parse_response(raw)

    # Extract content from parsed response
    if isinstance(parsed, dict):
        result_parts = []
        if parsed.get("thinking"):
            result_parts.append(f"<think>\n{parsed['thinking']}\n</think>")
        if parsed.get("content"):
            result_parts.append(parsed["content"])
        return "\n".join(result_parts) if result_parts else raw
    return raw


class Gemma4TextGen:
    """Text-only generation with Gemma 4 (no image/video input)."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "System prompt (optional)...",
                }),
                "text": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Your prompt here...",
                }),
                "max_tokens": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 64}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 64, "min": 1, "max": 256}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "execute"
    CATEGORY = "Gemma4"

    def execute(self, text, prompt="", max_tokens=1024, temperature=1.0,
                top_p=0.95, top_k=64, enable_thinking=False,
                keep_model_loaded=True, seed=42):
        torch.manual_seed(seed)
        pbar = ProgressBar(2)
        model, processor = load_model(keep_model_loaded)
        pbar.update(1)

        try:
            response = run_inference(
                model, processor, prompt, text,
                max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k,
                enable_thinking=enable_thinking,
            )
            pbar.update(2)
            return (response,)
        finally:
            if not keep_model_loaded:
                clear_model()


class Gemma4ImageUnderstanding:
    """Image understanding with Gemma 4 — accepts a single image or a batch treated as frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "System prompt (optional)...",
                }),
                "text": ("STRING", {
                    "default": "Describe this image in detail.",
                    "multiline": True,
                    "placeholder": "Your question about the image...",
                }),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 64}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 64, "min": 1, "max": 256}),
                "vision_token_budget": (VISION_TOKEN_BUDGETS, {"default": 280}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "execute"
    CATEGORY = "Gemma4"

    def execute(self, image, text, prompt="", max_tokens=512, temperature=1.0,
                top_p=0.95, top_k=64, vision_token_budget=280,
                enable_thinking=False, keep_model_loaded=True, seed=42):
        torch.manual_seed(seed)
        pbar = ProgressBar(2)
        model, processor = load_model(keep_model_loaded)
        pbar.update(1)

        # Single image vs batch: batch treated as sequential frames (video)
        is_batch = image.dim() == 4 and image.shape[0] > 1
        kw = {"video_frames": image} if is_batch else {"image": image}

        try:
            response = run_inference(
                model, processor, prompt, text,
                **kw,
                max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k,
                enable_thinking=enable_thinking,
                vision_token_budget=vision_token_budget,
            )
            pbar.update(2)
            return (response,)
        finally:
            if not keep_model_loaded:
                clear_model()


class Gemma4VideoUnderstanding:
    """Video understanding with Gemma 4 — accepts an image batch as video frames."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "video_frames": ("IMAGE",),
                "frame_count": ("INT", {"default": 16, "min": 1, "max": 128}),
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "System prompt (optional)...",
                }),
                "text": ("STRING", {
                    "default": "Describe this video.",
                    "multiline": True,
                    "placeholder": "Your question about the video...",
                }),
                "max_tokens": ("INT", {"default": 512, "min": 64, "max": 8192, "step": 64}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 64, "min": 1, "max": 256}),
                "vision_token_budget": (VISION_TOKEN_BUDGETS, {"default": 70}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "execute"
    CATEGORY = "Gemma4"

    def execute(self, video_frames, frame_count, text, prompt="", max_tokens=512,
                temperature=1.0, top_p=0.95, top_k=64, vision_token_budget=70,
                enable_thinking=False, keep_model_loaded=True, seed=42):
        torch.manual_seed(seed)
        pbar = ProgressBar(2)

        total_frames = video_frames.shape[0]
        if total_frames > frame_count:
            indices = np.linspace(0, total_frames - 1, frame_count, dtype=int)
            frames = video_frames[indices]
        else:
            frames = video_frames

        model, processor = load_model(keep_model_loaded)
        pbar.update(1)

        try:
            response = run_inference(
                model, processor, prompt, text,
                video_frames=frames,
                max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k,
                enable_thinking=enable_thinking,
                vision_token_budget=vision_token_budget,
            )
            pbar.update(2)
            return (response,)
        finally:
            if not keep_model_loaded:
                clear_model()


class Gemma4Multimodal:
    """Unified node: text-only, image understanding, or video understanding in one node."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "prompt": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "System prompt (optional)...",
                }),
                "text": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "placeholder": "Your prompt here...",
                }),
                "max_tokens": ("INT", {"default": 1024, "min": 64, "max": 8192, "step": 64}),
                "temperature": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 2.0, "step": 0.05}),
                "top_p": ("FLOAT", {"default": 0.95, "min": 0.0, "max": 1.0, "step": 0.05}),
                "top_k": ("INT", {"default": 64, "min": 1, "max": 256}),
                "vision_token_budget": (VISION_TOKEN_BUDGETS, {"default": 280}),
                "enable_thinking": ("BOOLEAN", {"default": False}),
                "keep_model_loaded": ("BOOLEAN", {"default": True}),
                "seed": ("INT", {"default": 42, "min": 0, "max": 2**32 - 1}),
            },
            "optional": {
                "image": ("IMAGE",),
                "video_frames": ("IMAGE",),
            },
        }

    RETURN_TYPES = ("STRING",)
    RETURN_NAMES = ("RESPONSE",)
    FUNCTION = "execute"
    CATEGORY = "Gemma4"

    def execute(self, text, prompt="", max_tokens=1024, temperature=1.0,
                top_p=0.95, top_k=64, vision_token_budget=280,
                enable_thinking=False, keep_model_loaded=True, seed=42,
                image=None, video_frames=None):
        torch.manual_seed(seed)
        pbar = ProgressBar(2)
        model, processor = load_model(keep_model_loaded)
        pbar.update(1)

        try:
            response = run_inference(
                model, processor, prompt, text,
                image=image,
                video_frames=video_frames,
                max_tokens=max_tokens, temperature=temperature,
                top_p=top_p, top_k=top_k,
                enable_thinking=enable_thinking,
                vision_token_budget=vision_token_budget,
            )
            pbar.update(2)
            return (response,)
        finally:
            if not keep_model_loaded:
                clear_model()


NODE_CLASS_MAPPINGS = {
    "Gemma4Multimodal": Gemma4Multimodal,
    "Gemma4TextGen": Gemma4TextGen,
    "Gemma4ImageUnderstanding": Gemma4ImageUnderstanding,
    "Gemma4VideoUnderstanding": Gemma4VideoUnderstanding,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "Gemma4Multimodal": "Gemma 4 Multimodal",
    "Gemma4TextGen": "Gemma 4 Text Generation",
    "Gemma4ImageUnderstanding": "Gemma 4 Image Understanding",
    "Gemma4VideoUnderstanding": "Gemma 4 Video Understanding",
}
