import argparse
import subprocess
from datetime import datetime
from pathlib import Path
from faster_whisper import WhisperModel
from diffusers import StableDiffusionPipeline
import torch

def ffmpeg_to_wav(inp: Path, out_wav: Path) -> None:
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["ffmpeg", "-y", "-i", str(inp), "-ac", "1", "-ar", "16000", str(out_wav)],
        check=True,
    )

def transcribe(wav_file: Path, whisper_size: str) -> str:
    model = WhisperModel(whisper_size, device="cpu", compute_type = "int8")
    segments, info = model.transcribe(str(wav_file), beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    print(f"Detected Language: {info.language}")
    print(f"Transcript: {text}")
    return text

def build_prompt(transcript: str, style: str ="realistic") -> tuple[str, str]:
    t = (transcript or "").strip().lower()

    if len(t.split()) <=3:
        subject = t
        base = (f"A High quality {style} photo of a {subject},"
                "centered in frame, full body, sharp focus, detailed,"
                "outdoor background, daylight")
    else :
        base = (f"{t}."
                f"{style}, high detail, sharp focus, good composition, cinematic light")
        
    negative = ("human, person, man, woman, face, portrait, selfie,"
                "blurry, low quality, watermark, text, deformed, extra limbs")
    
    return base, negative

    # prompt = (
        # f"A photo of a {t} sitting on grass in daylight, "
        # "centered, full body, looking at the camera, "
        # "realistic, high detail, sharp focus")

    # negative = ("human, person, man, woman, face, portrait, selfie, "
        # "blurry, low quality, watermark, text, deformed")
    # return prompt, negative 

def generate_image(prompt: str, negative: str, out_png: Path, steps: int, seed: int) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    pipe = pipe.to("cpu")

    generator = torch.Generator(device="cpu").manual_seed(seed)
    # print("FINAL PROMPT >>>", prompt)
    # print("FINAL NEGATIVE >>>", negative)
    image = pipe (prompt, negative_prompt=negative, num_inference_steps=steps, guidance_scale=9.0,generator=generator).images[0]
    image.save(out_png)
    print(f"Saved Image: {out_png}")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True, help = "Input audio file (mp3/m4a/wav/webm)")
    ap.add_argument("--seed", type = int, default=25, help="seed for repeatable results")
    ap.add_argument("--steps", type=int, default = 20, help="Diffusion steps (CPU: 15-20 recommended)")
    ap.add_argument("--Whisper", default="small", help="Whisper model: tiny/base/small/medium/large")
    ap.add_argument("--style", default="realistic", help="Style keyword (realistic/anime/small/medium/large")
    args =ap.parse_args()

    audio_in =Path(args.audio).resolve()
    if not audio_in.exists():
        raise FileNotFoundError(f"Audio file not found: {audio_in}")
    
    ts = datetime.now().strftime("%y%m%d_%H%M%S")
    out_dir = Path(__file__).resolve().parent / "outputs"
    wav_out= out_dir / f"{audio_in.stem}_{ts}.wav"
    png_out = out_dir / f"{audio_in.stem}_{ts}.png"

    ffmpeg_to_wav(audio_in, wav_out)
    transcript = transcribe(wav_out, args.Whisper)
    prompt, negative = build_prompt(transcript, style=args.style)
    print(f"\nFinal Prompt: {prompt}\nNegative: {negative}\n")

    generate_image(prompt, negative,png_out, args.steps, args.seed)

    subprocess.run(["cmd", "/c", "start", str(png_out)], check=False)

if __name__ == "__main__":
    main()