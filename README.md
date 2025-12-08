# 🤗 HuggingFace + Gradio 6 Tutorials

Fun, beginner-friendly Gradio apps using HuggingFace models.

**✨ No model downloads!** All apps use the HuggingFace Inference API.

## 📚 Tutorials

| # | Name | What it does | Demo |
|---|------|--------------|------|
| 01 | [Sentiment Explorer](tutorials/01-sentiment-explorer/) | Analyze text emotions | [▶️ jonathanagustin-sentiment-explorer.hf.space](https://jonathanagustin-sentiment-explorer.hf.space) |
| 02 | [Image Detective](tutorials/02-image-detective/) | Zero-shot image classification | [▶️ jonathanagustin-image-detective.hf.space](https://jonathanagustin-image-detective.hf.space) |
| 03 | [Whisper Transcriber](tutorials/03-whisper-transcriber/) | Speech-to-text | [▶️ jonathanagustin-whisper-transcriber.hf.space](https://jonathanagustin-whisper-transcriber.hf.space) |
| 04 | [Vision Chat](tutorials/04-vision-chat/) | Image captioning & visual Q&A | [▶️ jonathanagustin-vision-chat.hf.space](https://jonathanagustin-vision-chat.hf.space) |
| 05 | [Text Playground](tutorials/05-text-playground/) | Creative text generation | [▶️ jonathanagustin-text-playground.hf.space](https://jonathanagustin-text-playground.hf.space) |
| 06 | [Instant Translator](tutorials/06-instant-translator/) | Multi-language translation | [▶️ jonathanagustin-instant-translator.hf.space](https://jonathanagustin-instant-translator.hf.space) |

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

## 🏃 Run Locally

```bash
cd tutorials/01-sentiment-explorer
uv venv && source .venv/bin/activate
uv pip install -r requirements.txt
export HF_TOKEN=hf_your_token_here
python app.py
```

## 🔑 API Token

Get a free token at https://huggingface.co/settings/tokens

- **Local**: `export HF_TOKEN=hf_...`
- **HF Spaces**: Add as a Secret in Space Settings

## ⚙️ Environment Variables

All models are configurable via env vars:

| App | Variable | Default |
|-----|----------|---------|
| Sentiment | `MODEL_ID` | `distilbert/distilbert-base-uncased-finetuned-sst-2-english` |
| Image | `MODEL_ID` | `openai/clip-vit-base-patch32` |
| Whisper | `MODEL_ID` | `openai/whisper-large-v3-turbo` |
| Vision | `CAPTION_MODEL`, `VQA_MODEL` | `Salesforce/blip-*`, `dandelin/vilt-*` |
| Text | `MODEL_ID` | `Qwen/Qwen2.5-72B-Instruct` |
| Translator | `MODEL_EN_FR`, etc. | `Helsinki-NLP/opus-mt-*` |

## 📁 Structure

```
tutorials/
├── 01-sentiment-explorer/
│   ├── app.py           # Gradio app
│   ├── requirements.txt # Dependencies
│   └── README.md        # HF Spaces config
├── 02-image-detective/
│   └── ...
└── ...
```
