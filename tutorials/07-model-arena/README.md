---
title: Model Arena
emoji: 🏟️
colorFrom: red
colorTo: yellow
sdk: gradio
sdk_version: "6.0.2"
app_file: app.py
pinned: false
license: mit
---

## 🏟️ Model Arena

Compare responses from multiple LLMs side-by-side!

## Features

- Battle 3 models at once
- Configurable max tokens
- No model downloads - uses API

## Setup

Add your `HF_TOKEN` as a Secret in Space Settings.

## Environment Variables

- `MODEL_1`: First model (default: Qwen/Qwen2.5-72B-Instruct)
- `MODEL_2`: Second model (default: meta-llama/Llama-3.2-3B-Instruct)
- `MODEL_3`: Third model (default: HuggingFaceH4/zephyr-7b-beta)

