import os
import logging
import gradio as gr
from huggingface_hub import InferenceClient

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S",
)
logger = logging.getLogger(__name__)

# Get token from environment (set in HF Space secrets)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
logger.info(f"HF_TOKEN configured: {bool(HF_TOKEN)}")

client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()
logger.info("InferenceClient initialized")

# Dark mode JS
DARK_MODE_JS = """
function() {
    document.body.classList.add('dark');
    document.querySelector('gradio-app').style.backgroundColor = 'var(--background-fill-primary)';
}
"""

# Language pairs with their MarianMT models
LANGUAGE_PAIRS = {
    "English → French": "Helsinki-NLP/opus-mt-en-fr",
    "English → Spanish": "Helsinki-NLP/opus-mt-en-es",
    "English → German": "Helsinki-NLP/opus-mt-en-de",
    "French → English": "Helsinki-NLP/opus-mt-fr-en",
    "Spanish → English": "Helsinki-NLP/opus-mt-es-en",
    "German → English": "Helsinki-NLP/opus-mt-de-en",
}
logger.info(f"Loaded {len(LANGUAGE_PAIRS)} language pairs")


def translate(text: str, language_pair: str) -> str:
    """Translate text using selected language pair."""
    logger.info(f"translate() called, text length: {len(text)}, pair: {language_pair}")
    
    if not text.strip():
        logger.warning("Empty text received")
        return "📝 Enter text to translate!"
    
    try:
        model = LANGUAGE_PAIRS[language_pair]
        logger.info(f"Calling translation API with model: {model}")
        result = client.translation(text, model=model)
        logger.info(f"Translation: {result.translation_text[:100]}")
        return result.translation_text
    except Exception as e:
        logger.error(f"API error: {e}")
        return f"❌ Error: {e}"


logger.info("Building Gradio interface...")

with gr.Blocks(title="Instant Translator", theme=gr.themes.Soft(primary_hue="cyan"), js=DARK_MODE_JS) as demo:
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
logger.info("Starting Gradio server...")
demo.launch()
