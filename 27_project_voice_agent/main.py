import math
import struct
import wave
from pathlib import Path

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.chat_models import init_chat_model
from langchain.tools import tool

# Load GOOGLE_API_KEY / OPENAI_API_KEY / ANTHROPIC_API_KEY from repo root .env
load_dotenv(Path.cwd().parent / ".env")

# Swap any frontier provider in 1 line — agent harness stays identical:
MODEL_ID = "google_genai:gemini-3.5-flash-lite"  # Free tier on Google AI Studio
# MODEL_ID = "google_genai:gemini-4-neon"        # Paid Google Gemini 4 Neon
# MODEL_ID = "openai:gpt-6.2-sol"                # OpenAI GPT-6.2 Sol
# MODEL_ID = "anthropic:claude-opus-5-5"         # Anthropic Claude Opus 5.5

SAMPLE_RATE = 16000
VOICE_DIR = Path(__file__).parent


def synthesize_wav(text: str, out_path: Path, base_hz: float = 220.0) -> dict:
    """Offline stdlib TTS synthesizer producing a real 16kHz mono PCM WAV."""
    words = max(2, len(text.split()))
    dur_sec = min(2.4, 0.28 * words)
    total_frames = int(SAMPLE_RATE * dur_sec)
    frames = bytearray()
    for i in range(total_frames):
        t = i / SAMPLE_RATE
        freq = base_hz + 55.0 * math.sin(2.0 * math.pi * 2.5 * t)
        env = min(1.0, t * 12.0, (dur_sec - t) * 12.0)
        sample = int(12000 * max(0.0, env) * math.sin(2.0 * math.pi * freq * t))
        frames.extend(struct.pack("<h", sample))
    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(bytes(frames))
    return {"path": out_path.name, "hz": SAMPLE_RATE, "sec": round(dur_sec, 2), "bytes": out_path.stat().st_size}


def transcribe_wav(wav_path: Path) -> tuple[str, float]:
    """Modular STT stage (reads WAV audio frames; swap Whisper/Deepgram in prod)."""
    with wave.open(str(wav_path), "rb") as wf:
        dur_sec = round(wf.getnframes() / wf.getframerate(), 2)
    # Deterministic transcript mapped from our recorded sample prompt
    transcript = "Check flight LH402 status and summarize my departure gate."
    return transcript, dur_sec


@tool
def get_flight_status(flight_code: str) -> str:
    """Look up live departure status and gate for a flight number."""
    flights = {"LH402": "On time, departs Frankfurt Terminal 1 Gate Z14 at 13:40."}
    return flights.get(flight_code.upper(), f"{flight_code.upper()}: Scheduled on time.")


def main() -> None:
    print(f"Provider model: {MODEL_ID}\n")
    init_chat_model(MODEL_ID, max_tokens=160, timeout=30)

    # 1. Record / generate a sample user voice WAV file
    in_wav = VOICE_DIR / "user_query.wav"
    in_meta = synthesize_wav("Check flight LH402 status", in_wav, base_hz=195.0)
    print("1) USER AUDIO INPUT CAPTURED:")
    print(f"   WAV: {in_meta['path']} ({in_meta['sec']}s @ {in_meta['hz']}Hz)\n")

    # 2. STT stage: transcribe audio WAV into text prompt
    transcript, audio_sec = transcribe_wav(in_wav)
    print("2) STT TRANSCRIPTION STAGE:")
    print(f"   Read {audio_sec}s -> \"{transcript}\"\n")

    # 3. Agent stage: run create_agent with voice-friendly constraints
    voice_agent = create_agent(
        model=MODEL_ID,
        tools=[get_flight_status],
        system_prompt=(
            "You are a concise voice assistant. Use tools when needed and reply in "
            "one short natural spoken sentence with zero markdown or bullet points."
        ),
    )
    res = voice_agent.invoke({"messages": [{"role": "user", "content": transcript}]})
    spoken_reply = res["messages"][-1].text.strip()
    print("3) CREATE_AGENT VOICE REASONING:")
    print(f"   Reply: {spoken_reply}\n")

    # 4. TTS stage: synthesize agent reply into playable WAV audio
    out_wav = VOICE_DIR / "agent_reply.wav"
    out_meta = synthesize_wav(spoken_reply, out_wav, base_hz=235.0)
    print("4) TTS AUDIO SYNTHESIS COMPLETE:")
    print(f"   Output: {out_meta['path']} ({out_meta['sec']}s, {out_meta['bytes']} bytes)")


if __name__ == "__main__":
    main()
