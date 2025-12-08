#!/usr/bin/env python
import os
from huggingface_hub import HfApi

SPACES = [
    "jonathanagustin/sentiment-explorer",
    "jonathanagustin/image-detective",
    "jonathanagustin/whisper-transcriber",
    "jonathanagustin/vision-chat",
    "jonathanagustin/text-playground",
    "jonathanagustin/instant-translator",
    "jonathanagustin/model-arena",
    "jonathanagustin/flux-artist",
    "jonathanagustin/voice-summarizer",
    "jonathanagustin/ai-council",
]

def main():
    token = os.environ.get("HF_TOKEN")
    api = HfApi(token=token)

    print("Space Status:\n" + "-" * 60)
    for space in SPACES:
        try:
            info = api.space_info(space)
            status = info.runtime.stage if info.runtime else "unknown"
            error = info.runtime.raw.get("errorMessage") if info.runtime else None
            emoji = "✅" if status == "RUNNING" else "🔄" if "BUILD" in status or "START" in status else "❌"
            print(f"{emoji} {space:40} {status}")
            if error:
                first_line = error.splitlines()[0] if error else ""
                print(f"    error: {first_line[:200]}")
        except Exception as e:
            print(f"❌ {space:40} error: {e}")

if __name__ == "__main__":
    main()
