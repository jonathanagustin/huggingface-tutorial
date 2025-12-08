---
title: AI Council
emoji: 🏛️
colorFrom: yellow
colorTo: green
sdk: gradio
sdk_version: "6.0.2"
app_file: app.py
pinned: false
license: mit
---

## 🏛️ AI Council

Ask a question and get perspectives from multiple AI advisors!

## Features

- 3 AI advisors with different personas
- Automatic consensus synthesis
- Multi-model comparison
- No model downloads - uses API

## The Council

- **🧠 The Analyst**: Logical, data-driven responses
- **🎨 The Creative**: Imaginative, outside-the-box ideas
- **⚖️ The Pragmatist**: Practical, actionable advice

## Setup

Add your `HF_TOKEN` as a Secret in Space Settings.

## Environment Variables

- `ANALYST_MODEL`: default Qwen/Qwen2.5-72B-Instruct
- `CREATIVE_MODEL`: default HuggingFaceH4/zephyr-7b-beta
- `PRAGMATIST_MODEL`: default meta-llama/Llama-3.2-3B-Instruct

