# 🤗 HuggingFace + Gradio 6 Tutorials

Fun, beginner-friendly Gradio apps using HuggingFace models.

**✨ No model downloads!** All apps use the HuggingFace Inference API.

## 📚 Tutorials

### Basics

| # | Name | What it does | Demo |
| --- | ---- | ------------ | ---- |
| 01 | [Sentiment Explorer](tutorials/01-sentiment-explorer/) | Analyze text emotions | [▶️ Try it](https://jonathanagustin-sentiment-explorer.hf.space) |
| 02 | [Image Detective](tutorials/02-image-detective/) | Zero-shot image classification | [▶️ Try it](https://jonathanagustin-image-detective.hf.space) |
| 03 | [Whisper Transcriber](tutorials/03-whisper-transcriber/) | Speech-to-text | [▶️ Try it](https://jonathanagustin-whisper-transcriber.hf.space) |
| 04 | [Vision Chat](tutorials/04-vision-chat/) | Image captioning & visual Q&A | [▶️ Try it](https://jonathanagustin-vision-chat.hf.space) |
| 05 | [Text Playground](tutorials/05-text-playground/) | Creative text generation | [▶️ Try it](https://jonathanagustin-text-playground.hf.space) |
| 06 | [Instant Translator](tutorials/06-instant-translator/) | Multi-language translation | [▶️ Try it](https://jonathanagustin-instant-translator.hf.space) |

### Advanced

| # | Name | What it does | Demo |
| --- | ---- | ------------ | ---- |
| 07 | [Model Arena](tutorials/07-model-arena/) | Compare LLMs side-by-side | [▶️ Try it](https://jonathanagustin-model-arena.hf.space) |
| 08 | [FLUX Artist](tutorials/08-flux-artist/) | AI image generation | [▶️ Try it](https://jonathanagustin-flux-artist.hf.space) |
| 09 | [Voice Summarizer](tutorials/09-voice-summarizer/) | Audio → Transcript → Summary | [▶️ Try it](https://jonathanagustin-voice-summarizer.hf.space) |
| 10 | [AI Council](tutorials/10-ai-council/) | Multi-model consensus | [▶️ Try it](https://jonathanagustin-ai-council.hf.space) |

## 🚀 Deploy Your Own

Each tutorial folder contains everything you need for HF Spaces:

- `app.py` - the Gradio app
- `requirements.txt` - dependencies
- `README.md` - Space configuration

**To deploy:**

1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Select **Gradio** as the SDK
3. Drag & drop the contents of any tutorial folder
4. Add your `HF_TOKEN` in Space Settings → Secrets
5. Done! Your app is live.

## 🔎 Monitor Spaces

Quick status check for all tutorial Spaces (requires `HF_TOKEN`):

```bash
export HF_TOKEN=hf_your_token_here
python tools/check_spaces.py
```

This prints the runtime stage for every tutorial Space and surfaces the latest
error message if a Space is failing.

## 🏃 Run Locally

```bash
cd tutorials/01-sentiment-explorer
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
export HF_TOKEN=hf_your_token_here
python app.py
```

## 🔑 API Token

Get a free token at <https://huggingface.co/settings/tokens>

- **Local**: `export HF_TOKEN=hf_...`
- **HF Spaces**: Add as a Secret in Space Settings

## ⚙️ Environment Variables

All models are configurable via env vars:

- Sentiment: `MODEL_ID`
  (default: `distilbert/distilbert-base-uncased-finetuned-sst-2-english`)
- Image: `MODEL_ID`
  (default: `openai/clip-vit-base-patch32`)
- Whisper: `MODEL_ID`
  (default: `openai/whisper-large-v3-turbo`)
- Vision: `CAPTION_MODEL`, `VQA_MODEL`
  (default: `Salesforce/blip-*`, `dandelin/vilt-*`)
- Text: `MODEL_ID`
  (default: `Qwen/Qwen2.5-72B-Instruct`)
- Translator: `MODEL_EN_FR`, etc.
  (default: `Helsinki-NLP/opus-mt-*`)
- Arena: `MODEL_1`, `MODEL_2`, `MODEL_3`
  (default: various LLMs)
- FLUX: `MODEL_ID`
  (default: `black-forest-labs/FLUX.1-schnell`)
- Voice: `WHISPER_MODEL`, `LLM_MODEL`
  (default: Whisper + Qwen)
- Council: `ANALYST_MODEL`, `CREATIVE_MODEL`, `PRAGMATIST_MODEL`
  (default: various LLMs)

## 📁 Structure

```text
tutorials/
├── 01-sentiment-explorer/   # Text classification
├── 02-image-detective/      # Zero-shot image classification
├── 03-whisper-transcriber/  # Speech-to-text
├── 04-vision-chat/          # Image captioning + VQA
├── 05-text-playground/      # Text generation
├── 06-instant-translator/   # Translation
├── 07-model-arena/          # LLM comparison
├── 08-flux-artist/          # Image generation
├── 09-voice-summarizer/     # Audio pipeline
└── 10-ai-council/           # Multi-model consensus
```
