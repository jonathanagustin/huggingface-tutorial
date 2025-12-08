import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get token from environment (set in HF Space secrets)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()

# Language pairs with their MarianMT models
LANGUAGE_PAIRS = {
    "English → French": "Helsinki-NLP/opus-mt-en-fr",
    "English → Spanish": "Helsinki-NLP/opus-mt-en-es",
    "English → German": "Helsinki-NLP/opus-mt-en-de",
    "French → English": "Helsinki-NLP/opus-mt-fr-en",
    "Spanish → English": "Helsinki-NLP/opus-mt-es-en",
    "German → English": "Helsinki-NLP/opus-mt-de-en",
}


def translate(text: str, language_pair: str) -> str:
    """Translate text using selected language pair."""
    if not text.strip():
        return "📝 Enter text to translate!"
    
    try:
        model = LANGUAGE_PAIRS[language_pair]
        result = client.translation(text, model=model)
        return result.translation_text
    except Exception as e:
        return f"❌ Error: {e}"


with gr.Blocks() as demo:
    gr.Markdown("# 🌍 Instant Translator\nTranslate text between languages instantly!")

    with gr.Row(equal_height=True):
        with gr.Column():
            input_text = gr.Textbox(
                label="Source text",
                placeholder="Hello, how are you today?",
                lines=4,
                autofocus=True,
            )
            language_pair = gr.Dropdown(
                choices=list(LANGUAGE_PAIRS.keys()),
                value="English → French",
                label="Language pair",
            )
            btn = gr.Button("Translate 🚀", variant="primary")

        with gr.Column():
            output_text = gr.Textbox(
                label="Translation",
                lines=4,
                interactive=False,
            )

    btn.click(translate, inputs=[input_text, language_pair], outputs=output_text)
    input_text.submit(translate, inputs=[input_text, language_pair], outputs=output_text)

    gr.Examples(
        examples=[
            ["Hello, how are you today?", "English → French"],
            ["Machine learning is fascinating.", "English → Spanish"],
            ["I love programming with Python.", "English → German"],
        ],
        inputs=[input_text, language_pair],
    )

demo.queue()
demo.launch(title="Instant Translator", show_api=False)
