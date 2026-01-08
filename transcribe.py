#!/usr/bin/env python3
"""Transcribe audio using ElevenLabs Speech-to-Text API."""

import os
import sys
import requests
from dotenv import load_dotenv

load_dotenv()

API_KEY = os.getenv("ELEVENLABS_API_KEY")
API_URL = "https://api.elevenlabs.io/v1/speech-to-text"


def transcribe(file_path: str) -> dict:
    """Transcribe an audio file using ElevenLabs API."""
    if not API_KEY:
        raise ValueError("ELEVENLABS_API_KEY not found in environment")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    headers = {"xi-api-key": API_KEY}

    with open(file_path, "rb") as audio_file:
        files = {"file": audio_file}
        data = {"model_id": "scribe_v1"}

        response = requests.post(API_URL, headers=headers, files=files, data=data)
        response.raise_for_status()

    return response.json()


def main():
    if len(sys.argv) < 2:
        print("Usage: python transcribe.py <audio_file>")
        sys.exit(1)

    file_path = sys.argv[1]
    print(f"Transcribing: {file_path}")

    result = transcribe(file_path)
    print("\n--- Transcription ---")
    print(result.get("text", result))


if __name__ == "__main__":
    main()
