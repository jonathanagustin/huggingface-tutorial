# 🤗 HuggingFace + Gradio 6 Tutorials

Fun, beginner-friendly tutorials for running inference with HuggingFace models via Gradio apps.

**✨ No model downloads!** All tutorials use the HuggingFace Inference API.

## 📚 Tutorials

| # | Name | What it does |
|---|------|--------------|
| 01 | [Sentiment Explorer](tutorials/01-sentiment-explorer/) | Analyze text emotions with DistilBERT |
| 02 | [Image Detective](tutorials/02-image-detective/) | Zero-shot image classification with CLIP |
| 03 | [Whisper Transcriber](tutorials/03-whisper-transcriber/) | Speech-to-text with Whisper |
| 04 | [Vision Chat](tutorials/04-vision-chat/) | Image captioning & visual Q&A |
| 05 | [Text Playground](tutorials/05-text-playground/) | Creative text generation with Zephyr |
| 06 | [Instant Translator](tutorials/06-instant-translator/) | Multi-language translation |

## 🚀 Deploy to HuggingFace Spaces

Each tutorial folder contains:
- `app.py` - the Gradio app
- `requirements.txt` - dependencies
- `notebook.ipynb` - interactive tutorial

**To deploy:**
1. Go to [huggingface.co/new-space](https://huggingface.co/new-space)
2. Select **Gradio** as the SDK
3. Drag & drop `app.py` and `requirements.txt` from any tutorial folder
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

Or open the `notebook.ipynb` in Jupyter for an interactive walkthrough.

## 🔑 API Token

Get a free token at https://huggingface.co/settings/tokens

- **Local**: `export HF_TOKEN=hf_...`
- **HF Spaces**: Add as a Secret in Space Settings

## 📁 Structure

```
tutorials/
├── 01-sentiment-explorer/
│   ├── app.py           # Ready for HF Spaces
│   ├── requirements.txt # Dependencies
│   └── notebook.ipynb   # Tutorial notebook
├── 02-image-detective/
│   └── ...
└── ...
```
