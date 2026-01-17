#!/usr/bin/env python3
"""Transcribe audio using ElevenLabs Speech-to-Text API."""

import os
import sys
import json
from pathlib import Path
from dotenv import load_dotenv
from elevenlabs.client import ElevenLabs

load_dotenv()

API_KEY = os.getenv("ELEVENLABS_API_KEY")


def format_conversation_for_llm(words) -> str:
    """Format word-level transcription into speaker-based conversation format.

    Args:
        words: List of word objects from ElevenLabs transcription result.
              Each word has: text, start, end, type, speaker_id, logprob

    Returns:
        Formatted string with speaker turns for LLM input.
    """
    if not words:
        return ""

    conversation_parts = []
    current_speaker = None
    current_text = []

    for word in words:
        # Skip spacing tokens when building speaker turns
        if word.type == "spacing":
            current_text.append(word.text)
            continue

        # Check if speaker changed
        if word.speaker_id != current_speaker:
            # Save previous speaker's text if exists
            if current_speaker is not None and current_text:
                text = "".join(current_text).strip()
                if text:
                    conversation_parts.append(f"{current_speaker}: {text}")

            # Start new speaker turn
            current_speaker = word.speaker_id
            current_text = [word.text]
        else:
            # Continue current speaker's turn
            current_text.append(word.text)

    # Add the last speaker's text
    if current_speaker is not None and current_text:
        text = "".join(current_text).strip()
        if text:
            conversation_parts.append(f"{current_speaker}: {text}")

    return "\n".join(conversation_parts)


def format_conversation_with_timestamps(words) -> str:
    """Format word-level transcription with timestamps for detailed LLM analysis.

    Args:
        words: List of word objects from ElevenLabs transcription result.

    Returns:
        Formatted string with timestamps and speakers.
    """
    if not words:
        return ""

    conversation_parts = []
    current_speaker = None
    current_text = []
    turn_start_time = None

    for word in words:
        if word.type == "spacing":
            current_text.append(word.text)
            continue

        # Check if speaker changed
        if word.speaker_id != current_speaker:
            # Save previous speaker's text with timestamp
            if current_speaker is not None and current_text and turn_start_time is not None:
                text = "".join(current_text).strip()
                if text:
                    conversation_parts.append(
                        f"[{turn_start_time:.2f}s] {current_speaker}: {text}"
                    )

            # Start new speaker turn
            current_speaker = word.speaker_id
            current_text = [word.text]
            turn_start_time = word.start
        else:
            current_text.append(word.text)

    # Add the last speaker's text
    if current_speaker is not None and current_text and turn_start_time is not None:
        text = "".join(current_text).strip()
        if text:
            conversation_parts.append(
                f"[{turn_start_time:.2f}s] {current_speaker}: {text}"
            )

    return "\n".join(conversation_parts)


def create_llm_prompt(words, task: str = "summarize") -> str:
    """Create a complete LLM prompt with formatted conversation.

    Args:
        words: List of word objects from ElevenLabs transcription result.
        task: Type of analysis to request. Options:
              - "summarize": General conversation summary
              - "action_items": Extract action items and decisions
              - "sentiment": Analyze sentiment per speaker
              - "topics": Identify main topics discussed

    Returns:
        Complete prompt ready for LLM API call.
    """
    conversation = format_conversation_for_llm(words)

    prompts = {
        "summarize": f"""Below is a transcribed conversation with speaker diarization. Please provide a concise summary of the conversation, highlighting key points discussed by each speaker.

Conversation:
{conversation}

Please provide:
1. A brief overall summary
2. Key points from each speaker
3. Any conclusions or outcomes""",

        "action_items": f"""Below is a transcribed conversation. Please extract all action items, decisions, and next steps mentioned.

Conversation:
{conversation}

Please list:
1. Action items (who should do what)
2. Decisions made
3. Next steps or follow-ups""",

        "sentiment": f"""Below is a transcribed conversation. Analyze the sentiment and tone of each speaker.

Conversation:
{conversation}

For each speaker, describe:
1. Overall sentiment (positive/negative/neutral)
2. Key emotional moments
3. Communication style""",

        "topics": f"""Below is a transcribed conversation. Identify and summarize the main topics discussed.

Conversation:
{conversation}

Please provide:
1. Main topics (in order of discussion)
2. Brief summary of what was said about each topic
3. How topics relate to each other"""
    }

    return prompts.get(task, prompts["summarize"])


def save_transcription_result(result, output_path: str):
    """Save transcription result to JSON file.

    Args:
        result: ElevenLabs transcription result object
        output_path: Path to save the JSON file
    """
    # Convert result to dictionary format
    data = {
        "text": result.text if hasattr(result, 'text') else "",
        "words": []
    }

    # Save word-level data with all metadata
    if hasattr(result, 'words') and result.words:
        for word in result.words:
            data["words"].append({
                "text": word.text,
                "start": word.start,
                "end": word.end,
                "type": word.type,
                "speaker_id": word.speaker_id,
                "logprob": word.logprob if hasattr(word, 'logprob') else None,
            })

    # Save to JSON file
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"Transcription saved to: {output_path}")


def load_transcription_result(input_path: str) -> dict:
    """Load transcription result from JSON file.

    Args:
        input_path: Path to the JSON file

    Returns:
        Dictionary with 'text' and 'words' keys
    """
    with open(input_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def transcribe_and_save(file_path: str, output_path: str | None = None):
    """Transcribe an audio file and save the result.

    Args:
        file_path: Path to audio file
        output_path: Path to save JSON result (optional, auto-generated if not provided)
    """
    if not API_KEY:
        raise ValueError("ELEVENLABS_API_KEY not found in environment")

    if not os.path.exists(file_path):
        raise FileNotFoundError(f"Audio file not found: {file_path}")

    # Generate output path if not provided
    if output_path is None:
        audio_path = Path(file_path)
        output_path = str(audio_path.with_suffix('.json'))

    print(f"Transcribing: {file_path}")

    client = ElevenLabs(api_key=API_KEY)

    with open(file_path, "rb") as audio_file:
        result = client.speech_to_text.convert(
            file=audio_file,
            model_id="scribe_v2",
            language_code="hun",
            num_speakers=5,
            diarize=True,
        )

    # Save the result
    save_transcription_result(result, output_path)

    return result


def format_from_file(input_path: str, output_format: str = "conversation"):
    """Load transcription from file and format it for LLM.

    Args:
        input_path: Path to JSON transcription file
        output_format: Format type - "conversation", "timestamps", or "prompt"
    """
    data = load_transcription_result(input_path)

    # Convert word dictionaries to simple objects for formatting functions
    class Word:
        def __init__(self, word_dict):
            self.text = word_dict['text']
            self.start = word_dict['start']
            self.end = word_dict['end']
            self.type = word_dict['type']
            self.speaker_id = word_dict['speaker_id']
            self.logprob = word_dict.get('logprob')

    words = [Word(w) for w in data['words']]

    if output_format == "conversation":
        return format_conversation_for_llm(words)
    elif output_format == "timestamps":
        return format_conversation_with_timestamps(words)
    elif output_format == "prompt":
        return create_llm_prompt(words, task="summarize")
    else:
        raise ValueError(f"Unknown format: {output_format}")


def main():
    if len(sys.argv) < 2:
        print("Usage:")
        print("  Phase 1 - Transcribe: python transcribe.py <audio_file> [output.json]")
        print("  Phase 2 - Format:     python transcribe.py --format <transcription.json> [conversation|timestamps|prompt]")
        sys.exit(1)

    # Phase 2: Format existing transcription
    if sys.argv[1] == "--format":
        if len(sys.argv) < 3:
            print("Error: Please provide transcription JSON file")
            sys.exit(1)

        json_file = sys.argv[2]
        output_format = sys.argv[3] if len(sys.argv) > 3 else "conversation"

        formatted = format_from_file(json_file, output_format)
        print(formatted)

    # Phase 1: Transcribe audio file
    else:
        audio_file = sys.argv[1]
        output_file = sys.argv[2] if len(sys.argv) > 2 else None

        result = transcribe_and_save(audio_file, output_file)

        print("\n--- Full Text ---")
        print(result.text if hasattr(result, 'text') else result)


if __name__ == "__main__":
    main()
