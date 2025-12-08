# 🤗 HuggingFace + Gradio 6 Tutorials

Fun, beginner-friendly tutorials for running inference with HuggingFace models via beautiful Gradio 6 apps.

**✨ No model downloads required!** All tutorials use the HuggingFace Inference API to query models remotely.

## 🚀 Quick Start (with uv)

```bash
# Install uv if you haven't
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create venv and install deps
uv venv
source .venv/bin/activate  # or `.venv\Scripts\activate` on Windows
uv pip install -r requirements.txt
```

## 📚 Tutorials

| # | Name | What it does | API Model |
|---|------|--------------|-----------|
| 01 | [Sentiment Explorer](tutorials/01-sentiment-explorer/) | Analyze text emotions | DistilBERT |
| 02 | [Image Detective](tutorials/02-image-detective/) | Zero-shot image classification | CLIP |
| 03 | [Whisper Transcriber](tutorials/03-whisper-transcriber/) | Speech-to-text | Whisper |
| 04 | [Vision Chat](tutorials/04-vision-chat/) | Image captioning & visual Q&A | BLIP + ViLT |
| 05 | [Text Playground](tutorials/05-text-playground/) | Creative text generation | Zephyr-7B |
| 06 | [Instant Translator](tutorials/06-instant-translator/) | Multi-language translation | MarianMT |

## 🏃 Running a Tutorial

Open the notebook in Jupyter and run the cells:

```bash
cd tutorials/01-sentiment-explorer
jupyter notebook notebook.ipynb
```

Or launch directly with Python (extract the code first):

```bash
# Each notebook has a pip install cell + main code cell
# Run them in order in your Python environment
```

## 💡 How It Works

These tutorials use `huggingface_hub.InferenceClient` to query models via the free HuggingFace Inference API:

```python
from huggingface_hub import InferenceClient

client = InferenceClient()
result = client.text_classification("I love this!", model="distilbert-base-uncased-finetuned-sst-2-english")
```

**Benefits:**
- ⚡ No model downloads (models run on HF servers)
- 🪶 Lightweight dependencies (just `gradio` + `huggingface_hub`)
- 🆓 Free tier available (rate-limited)
- 🔑 Optional: Set `HF_TOKEN` env var for higher rate limits

## 🔑 API Token (Optional)

For higher rate limits, create a free token at https://huggingface.co/settings/tokens and set it:

```bash
export HF_TOKEN=hf_your_token_here
```

## 🧹 Cleanup

No model cache to clean up! Just deactivate the venv:

```bash
deactivate
```
