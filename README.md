# 🤗 HuggingFace + Gradio 6 Tutorials

Fun, beginner-friendly tutorials for running inference with HuggingFace models via beautiful Gradio 6 apps.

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

| # | Name | Model | Size | What you'll build |
|---|------|-------|------|-------------------|
| 01 | [Sentiment Explorer](tutorials/01-sentiment-explorer/) | DistilBERT | ~260MB | Emoji-powered sentiment analyzer |
| 02 | [Image Detective](tutorials/02-image-detective/) | SigLIP | ~400MB | Zero-shot image classifier with custom labels |
| 03 | [Whisper Transcriber](tutorials/03-whisper-transcriber/) | Whisper Tiny | ~150MB | Speech-to-text with mic recording |
| 04 | [Vision Chat](tutorials/04-vision-chat/) | BLIP + ViLT | ~1GB | Image captioning & visual Q&A |
| 05 | [Text Playground](tutorials/05-text-playground/) | SmolLM2 | ~500MB | Creative text generation |
| 06 | [Instant Translator](tutorials/06-instant-translator/) | MarianMT | ~300MB | Real-time language translation |

## 🏃 Running a Tutorial

```bash
cd tutorials/01-sentiment-explorer
# In Jupyter
jupyter notebook notebook.ipynb

# Or run the last cell directly
python -c "exec(open('notebook.ipynb').read())"  # not recommended, use jupyter
```

## 💡 Tips

- Models download to `~/.cache/huggingface` on first run
- Delete cache to free space: `rm -rf ~/.cache/huggingface`
- All tutorials work on CPU (slower) or GPU (faster)
- Each notebook is self-contained—run cells top to bottom

## 🧹 Cleanup

```bash
# Remove downloaded models
rm -rf ~/.cache/huggingface

# Deactivate venv
deactivate
```
