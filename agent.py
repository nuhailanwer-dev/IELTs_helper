"""
IELTS Listening & Speaking Agent
==================================
STT  : nvidia/parakeet_realtime_eou_120m-v1  (NeMo)
TTS  : nvidia/tts_en_fastpitch + HiFi-GAN vocoder (NeMo)
Brain: LM Studio  →  http://localhost:1234/v1/chat/completions
       Model      :  gemma-2-2b-it
       Context    :  4096 tokens
"""

import os
import sys
import queue
import threading
import tempfile
import time
import json
import re

import numpy as np
import sounddevice as sd
import soundfile as sf
import requests

# ── NeMo imports (installed separately, see setup.sh) ──────────────────────
try:
    import nemo.collections.asr as nemo_asr
    import nemo.collections.tts as nemo_tts
    import torch
except ImportError:
    print("[ERROR] NeMo not installed. Run setup.sh first.")
    sys.exit(1)


# ═══════════════════════════════════════════════════════════════════════════
#  CONFIG
# ═══════════════════════════════════════════════════════════════════════════

LM_STUDIO_URL   = "http://localhost:1234/v1/chat/completions"
LM_MODEL        = "gemma-2-2b-it"
MAX_TOKENS      = 256          # keep responses short for speaking speed
TEMPERATURE     = 0.7
SAMPLE_RATE     = 16000        # parakeet expects 16 kHz mono
TTS_SAMPLE_RATE = 22050        # FastPitch output rate
SILENCE_THRESH  = 0.015        # RMS threshold for end-of-speech detection
SILENCE_SEC     = 1.2          # seconds of silence before cutting recording
MAX_REC_SEC     = 30           # max single recording length

SYSTEM_PROMPT = """You are an expert IELTS examiner conducting a speaking or listening practice session.

Rules:
- Ask ONE clear IELTS-style question or give ONE short prompt at a time.
- After the student responds, give concise, actionable feedback (band score hint, vocabulary tip, grammar note).
- For listening tasks, describe a short audio scenario then ask a comprehension question.
- Keep all responses under 80 words so they are speakable.
- Use formal but encouraging tone.
- Never break character.
"""

# ═══════════════════════════════════════════════════════════════════════════
#  MODEL LOADING  (done once at startup)
# ═══════════════════════════════════════════════════════════════════════════

def load_models():
    print("[INFO] Loading STT model (parakeet) …")
    stt_model = nemo_asr.models.ASRModel.from_pretrained(
        model_name="nvidia/parakeet_realtime_eou_120m-v1"
    )
    stt_model.eval()
    # Force CPU if VRAM is tight (model+LLM already use ~2.8 GB)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stt_model = stt_model.to(device)
    print(f"[INFO] STT on {device}")

    print("[INFO] Loading TTS model (FastPitch + HiFi-GAN) …")
    spec_gen = nemo_tts.models.FastPitchModel.from_pretrained(
        model_name="nvidia/tts_en_fastpitch"
    )
    vocoder = nemo_tts.models.HifiGanModel.from_pretrained(
        model_name="nvidia/tts_hifigan"       # lightweight vocoder bundled with NeMo
    )
    spec_gen.eval()
    vocoder.eval()
    # TTS runs on CPU to leave GPU for LLM
    spec_gen = spec_gen.to("cpu")
    vocoder  = vocoder.to("cpu")
    print("[INFO] TTS on CPU")

    return stt_model, spec_gen, vocoder


# ═══════════════════════════════════════════════════════════════════════════
#  STT  ─  record mic → transcript
# ═══════════════════════════════════════════════════════════════════════════

def record_until_silence(samplerate=SAMPLE_RATE) -> np.ndarray:
    """Stream mic audio; return numpy array when silence detected."""
    frames = []
    silent_chunks = 0
    chunk_size = int(samplerate * 0.2)          # 200 ms chunks
    required_silent = int(SILENCE_SEC / 0.2)    # chunks needed to stop

    print("[MIC] Listening …  (speak now)")
    with sd.InputStream(samplerate=samplerate, channels=1,
                        dtype="float32", blocksize=chunk_size) as stream:
        while True:
            audio, _ = stream.read(chunk_size)
            frames.append(audio.copy())
            rms = float(np.sqrt(np.mean(audio**2)))
            if rms < SILENCE_THRESH:
                silent_chunks += 1
            else:
                silent_chunks = 0
            # Stop on silence or max length
            total_sec = len(frames) * 0.2
            if silent_chunks >= required_silent and total_sec > 1.0:
                break
            if total_sec >= MAX_REC_SEC:
                break

    audio_np = np.concatenate(frames, axis=0).flatten()
    print(f"[MIC] Captured {len(audio_np)/samplerate:.1f}s of audio")
    return audio_np


def transcribe(stt_model, audio_np: np.ndarray) -> str:
    """Write audio to temp WAV, transcribe with parakeet."""
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as f:
        sf.write(f.name, audio_np, SAMPLE_RATE)
        tmp_path = f.name
    try:
        result = stt_model.transcribe([tmp_path])
        text = result[0] if isinstance(result[0], str) else result[0].text
    finally:
        os.unlink(tmp_path)
    print(f"[STT] → \"{text}\"")
    return text.strip()


# ═══════════════════════════════════════════════════════════════════════════
#  LLM  ─  call LM Studio
# ═══════════════════════════════════════════════════════════════════════════

def chat_with_llm(messages: list) -> str:
    """
    POST to LM Studio OpenAI-compat endpoint.
    NOTE: LM Studio uses /v1/chat/completions with the standard
          OpenAI messages[] format — NOT the /api/v1/chat endpoint
          (that's the newer stateful API with different fields).
    """
    payload = {
        "model": LM_MODEL,
        "messages": messages,
        "max_tokens": MAX_TOKENS,
        "temperature": TEMPERATURE,
        "stream": False,
        # Recommended for constrained VRAM: keep context tight
        "context_length": 4096,
    }
    try:
        resp = requests.post(LM_STUDIO_URL, json=payload, timeout=30)
        resp.raise_for_status()
        data = resp.json()
        reply = data["choices"][0]["message"]["content"].strip()
    except requests.exceptions.ConnectionError:
        reply = "Sorry, I cannot reach the LM Studio server. Please make sure it is running."
    except Exception as e:
        reply = f"LLM error: {e}"
    print(f"[LLM] → \"{reply[:80]}…\"" if len(reply) > 80 else f"[LLM] → \"{reply}\"")
    return reply


# ═══════════════════════════════════════════════════════════════════════════
#  TTS  ─  text → speech → play
# ═══════════════════════════════════════════════════════════════════════════

def speak(spec_gen, vocoder, text: str):
    """Synthesise text and play through speakers."""
    # FastPitch works best with clean text; strip markdown/asterisks
    clean = re.sub(r"[*_`#]", "", text).strip()
    print(f"[TTS] Speaking …")
    with torch.no_grad():
        parsed   = spec_gen.parse(clean)
        spectrogram = spec_gen.generate_spectrogram(tokens=parsed)
        audio    = vocoder.convert_spectrogram_to_audio(spec=spectrogram)

    audio_np = audio.squeeze().cpu().numpy()
    sd.play(audio_np, samplerate=TTS_SAMPLE_RATE, blocking=True)


# ═══════════════════════════════════════════════════════════════════════════
#  MAIN LOOP
# ═══════════════════════════════════════════════════════════════════════════

def main():
    print("=" * 60)
    print("  IELTS Speaking & Listening Agent")
    print("  STT: parakeet_realtime_eou_120m  |  TTS: FastPitch")
    print(f"  Brain: LM Studio → {LM_MODEL}")
    print("=" * 60)

    stt_model, spec_gen, vocoder = load_models()

    # Conversation history (OpenAI format)
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Kick off with the examiner's opening question
    opening = chat_with_llm(messages + [
        {"role": "user", "content": "Begin the IELTS speaking test. Introduce yourself and ask the first Part 1 question."}
    ])
    messages.append({"role": "assistant", "content": opening})
    speak(spec_gen, vocoder, opening)

    while True:
        print("\n[─] Press ENTER to start speaking (or type 'q' to quit): ", end="")
        cmd = input().strip().lower()
        if cmd == "q":
            print("[INFO] Session ended. Goodbye!")
            break

        # 1. Record & transcribe
        audio = record_until_silence()
        user_text = transcribe(stt_model, audio)
        if not user_text:
            print("[WARN] Nothing detected, try again.")
            continue

        # 2. Add to history and query LLM
        messages.append({"role": "user", "content": user_text})

        # Prune history if approaching context limit (rough token estimate)
        while len(str(messages)) > 12000:   # ~3000 tokens safety margin
            if len(messages) > 2:
                messages.pop(1)             # remove oldest non-system message

        reply = chat_with_llm(messages)
        messages.append({"role": "assistant", "content": reply})

        # 3. Speak the reply
        speak(spec_gen, vocoder, reply)


if __name__ == "__main__":
    main()
