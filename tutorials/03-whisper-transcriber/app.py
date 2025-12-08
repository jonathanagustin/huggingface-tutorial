import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get token from environment (set in HF Space secrets)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()


def transcribe(audio) -> str:
    """Transcribe audio file or recording."""
    if audio is None:
        return "🎤 Record or upload audio first!"
    
    try:
        result = client.automatic_speech_recognition(
            audio,
            model="openai/whisper-tiny",
        )
        return result.text
    except Exception as e:
        return f"❌ Error: {e}"


with gr.Blocks() as demo:
    gr.Markdown("# 🎙️ Whisper Transcriber\nRecord your voice or upload an audio file to get a transcription.")

    with gr.Row(equal_height=True):
        with gr.Column():
            mic = gr.Audio(sources=["microphone"], type="filepath", label="🎤 Record")
        with gr.Column():
            upload = gr.Audio(sources=["upload"], type="filepath", label="📁 Upload")

    output = gr.Textbox(label="Transcription", lines=4, interactive=False)

    with gr.Row():
        btn_mic = gr.Button("Transcribe Recording", variant="primary")
        btn_upload = gr.Button("Transcribe Upload", variant="secondary")

    btn_mic.click(transcribe, inputs=mic, outputs=output)
    btn_upload.click(transcribe, inputs=upload, outputs=output)

demo.queue()
demo.launch(title="Whisper Transcriber", show_api=False)
