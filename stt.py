from faster_whisper import WhisperModel

AUDIO = "input2.wav"

model = WhisperModel("small", device="cpu", compute_type="int8")
segments, info = model.transcribe(AUDIO, beam_size=5)
print("Dected language",info.language)

text =" ".join(seg.text.strip() for seg in segments)
print("\n ---Transcribe---")
print(text)