# 🤗 HuggingFace + Gradio 6 Tutorials

Fun, beginner-friendly Gradio apps using HuggingFace models.

**✨ No model downloads!** All apps use the HuggingFace Inference API.

## 📚 Tutorials

| # | Name | What it does | Live Demo |
|---|------|--------------|-----------|
| 01 | [Sentiment Explorer](tutorials/01-sentiment-explorer/) | Analyze text emotions | [▶️ Try it](https://huggingface.co/spaces/jonathanagustin/sentiment-explorer) |
| 02 | [Image Detective](tutorials/02-image-detective/) | Zero-shot image classification | [▶️ Try it](https://huggingface.co/spaces/jonathanagustin/image-detective) |
| 03 | [Whisper Transcriber](tutorials/03-whisper-transcriber/) | Speech-to-text | [▶️ Try it](https://huggingface.co/spaces/jonathanagustin/whisper-transcriber) |
| 04 | [Vision Chat](tutorials/04-vision-chat/) | Image captioning & visual Q&A | [▶️ Try it](https://huggingface.co/spaces/jonathanagustin/vision-chat) |
| 05 | [Text Playground](tutorials/05-text-playground/) | Creative text generation | [▶️ Try it](https://huggingface.co/spaces/jonathanagustin/text-playground) |
| 06 | [Instant Translator](tutorials/06-instant-translator/) | Multi-language translation | [▶️ Try it](https://huggingface.co/spaces/jonathanagustin/instant-translator) |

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
