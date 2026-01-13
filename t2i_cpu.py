from diffusers import StableDiffusionPipeline
import torch
from pathlib import Path

MODEL = "runwayml/stable-diffusion-v1-5"
pipe = StableDiffusionPipeline.from_pretrained(MODEL)
pipe = pipe.to("cpu")

prompt = "A curious person standing in a neon-lit room, looking at a glowing holographic screen, cinematic lighting, ultra detailed, sharp focus, 35mm photo "
negative = "blurry, low quality, water mark, text, deformed"

image = pipe(prompt, negative_prompt = negative, num_inference_steps = 20, guidance_scale = 7.5).images[0]

out_dir = Path(__file__).resolve().parent / "outputs"
out_dir.mkdir(exist_ok=True)
out_path = out_dir / "out.png"
image.save(out_path)
print(f"Saved {out_path}")
