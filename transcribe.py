#!/usr/bin/env python3
"""Transcribe audio using ElevenLabs Speech-to-Text API."""

import os
import sys
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()

API_KEY = os.getenv("ELEVENLABS_API_KEY")


def transcribe(file_path: str) -> dict:
    """Transcribe an audio file using ElevenLabs API."""
    if not API_KEY:
        raise ValueError("ELEVENLABS_API_KEY not found in environment")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    client = ElevenLabs(api_key=API_KEY)

    with open(file_path, "rb") as audio_file:
        result = client.speech_to_text.convert(
            file=audio_file,
            model_id="scribe_v2",
            language_code="hun",
            num_speakers=5,
            diarize=True,
        )

    return result


def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_file>")
        sys.exit(1)

    file_path = sys.argv[1]
    print(f"Transcribing: {file_path}")

    result = transcribe(file_path)
    print("\n--- Transcription ---")
    print(result.text if hasattr(result, 'text') else result)


if __name__ == "__main__":
    main()
