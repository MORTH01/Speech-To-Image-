import subprocess
from datetime import datetime
from pathlib import Path
import streamlit as st
from faster_whisper import WhisperModel
from diffusers import StableDiffusionPipeline
import torch

def ffmpeg_to_wav (input_path: Path,wav_out: Path) -> None:
    wav_out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-i", str(input_path), "-ac", "1", "-ar", "16000", str(wav_out)], check=True, capture_output=True, text=True)

@st.cache_resource
def load_whisper(model_size: str):
    return WhisperModel(model_size, device="cpu", compute_type="int8")
@st.cache_resource
def load_sd():
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    return pipe.to("cpu")

def transcribe(wav_path: Path, whisper_size: str) -> tuple[str, str]:
    model = load_whisper(whisper_size)
    segments, info = model.transcribe(str(wav_path), beam_size=5)
    text = " ".join(seg.text.strip() for seg in segments).strip()
    return info.language, text

def build_prompt(transcript: str, style: str) -> tuple[str, str]:
    t = (transcript or "").strip()

    if len(t.split()) <= 3:
        prompt = (
            f"A high quality {style} photo of a {t}, centered in frame, full body, sharp focus, detailed, outdoor background, daylight"
        )
    else:
        prompt = (
            f"{t}. {style}, high detail, sharp focus, good composition, cinematic lighting"
        )

    negative = (
        "human, person, man, woman, face, portrait, selfie, blurry, low quality, watermark, text, deformed, extra limbs"
    )
    return prompt, negative

def generate_image(prompt: str, negative: str, steps: int, seed: int, out_png: Path) -> None:
    out_png.parent.mkdir(parents=True, exist_ok=True)
    pipe = load_sd()
    gen = torch.Generator(device="cpu").manual_seed(seed)

    image = pipe(
        prompt, negative_prompt=negative, num_inference_steps=steps, guidance_scale=9.0, generator=gen
    ).images[0]

    image.save(out_png)

    st.set_page_config(page_title="Speech → Image (Local)", page_icon="🎙️", layout="centered")
st.title("🎙️ Speech → Image (Local AI)")
st.caption("Whisper (local STT) → Prompt Builder → Stable Diffusion (CPU)")

with st.sidebar:
    st.header("Settings")
    whisper_size = st.selectbox("Whisper model", ["tiny", "base", "small", "medium"], index=2)
    style = st.selectbox("Style", ["realistic", "anime", "watercolor", "3d render", "pixel art"], index=0)
    steps = st.slider("Diffusion steps (CPU)", 10, 35, 25, 1)
    seed = st.number_input("Seed", min_value=0, max_value=999999, value=42, step=1)

uploaded = st.file_uploader("Upload audio (mp3 / wav / m4a / webm)", type=["mp3", "wav", "m4a", "webm"])

if uploaded:
    workdir = Path(__file__).resolve().parent
    out_dir = workdir / "outputs"
    out_dir.mkdir(exist_ok=True)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    audio_path = out_dir / f"upload_{ts}_{uploaded.name}"
    wav_path = out_dir / f"upload_{ts}.wav"
    img_path = out_dir / f"image_{ts}.png"
    transcript_path = out_dir / f"transcript_{ts}.txt"

    audio_path.write_bytes(uploaded.getbuffer())

    st.audio(uploaded.getvalue())

    if st.button("Transcribe"):
        with st.spinner("Converting audio → WAV..."):
            ffmpeg_to_wav(audio_path, wav_path)

        with st.spinner("Transcribing with Whisper..."):
            lang, transcript = transcribe(wav_path, whisper_size)

        st.success(f"Detected language: {lang}")
        st.text_area("Transcript", transcript, height=100)

        prompt, negative = build_prompt(transcript, style)
        st.text_area("Generated Prompt (editable)", prompt, height=120, key="prompt_edit")
        st.text_area("Negative Prompt (editable)", negative, height=120, key="neg_edit")

        transcript_path.write_text(f"LANG={lang}\nTRANSCRIPT={transcript}\n", encoding="utf-8")
        st.info(f"Saved transcript: {transcript_path.name}")

    if st.button("Generate Image"):
        prompt = st.session_state.get("prompt_edit", "")
        negative = st.session_state.get("neg_edit", "")
        if not prompt.strip():
            st.error("Prompt is empty. Transcribe first or type a prompt.")
        else:
            with st.spinner("Generating image (CPU… this can take a while)..."):
                generate_image(prompt, negative, steps, seed, img_path)

            st.success(f"Saved image: {img_path.name}")
            st.image(str(img_path), caption="Result", use_container_width=True)

            with open(img_path, "rb") as f:
                st.download_button("Download image", f, file_name=img_path.name, mime="image/png")