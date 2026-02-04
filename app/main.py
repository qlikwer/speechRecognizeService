import uuid
import subprocess
from fastapi import FastAPI, UploadFile, File, HTTPException
from faster_whisper import WhisperModel
import os

app = FastAPI()

model = WhisperModel(
    "small",
    device="cpu",
    compute_type="int8"
)

TMP_DIR = "/tmp/audio"
os.makedirs(TMP_DIR, exist_ok=True)


def ogg_to_wav(input_path: str, output_path: str):
    cmd = [
        "ffmpeg",
        "-y",
        "-i", input_path,
        "-ar", "16000",
        "-ac", "1",
        output_path
    ]
    subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@app.post("/stt")
async def speech_to_text(file: UploadFile = File(...)):
    if not file.filename.endswith(".ogg"):
        raise HTTPException(status_code=400, detail="Only .ogg files supported")

    uid = str(uuid.uuid4())
    ogg_path = f"{TMP_DIR}/{uid}.ogg"
    wav_path = f"{TMP_DIR}/{uid}.wav"

    with open(ogg_path, "wb") as f:
        f.write(await file.read())

    ogg_to_wav(ogg_path, wav_path)

    segments, info = model.transcribe(
        wav_path,
        language="ru",
        beam_size=5
    )

    text = " ".join([segment.text for segment in segments])

    os.remove(ogg_path)
    os.remove(wav_path)

    return {
        "language": info.language,
        "duration": info.duration,
        "text": text.strip()
    }


