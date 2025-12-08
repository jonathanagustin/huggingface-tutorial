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


def generate(prompt: str, max_tokens: int, temperature: float) -> str:
    """Generate text from prompt."""
    logger.info(f"generate() called, prompt length: {len(prompt)}, max_tokens: {max_tokens}, temp: {temperature}")
    
    if not prompt.strip():
        logger.warning("Empty prompt received")
        return "✏️ Enter a prompt!"
    
    try:
        logger.info("Calling chat.completions API...")
        response = client.chat.completions.create(
            model="HuggingFaceH4/zephyr-7b-beta",
            messages=[{"role": "user", "content": prompt}],
            max_tokens=max_tokens,
            temperature=temperature,
        )
        output = response.choices[0].message.content
        logger.info(f"Generated {len(output)} chars")
        return output
    except Exception as e:
        logger.error(f"API error: {e}")
        return f"❌ Error: {e}"


logger.info("Building Gradio interface...")

with gr.Blocks(title="Text Playground", theme=gr.themes.Soft(primary_hue="pink"), js=DARK_MODE_JS) as demo:
    gr.Markdown("# ✍️ Text Playground\nGenerate creative text with powerful language models!")

    prompt = gr.Textbox(
        label="Your prompt",
        placeholder="Write a haiku about coding...",
        lines=3,
        autofocus=True,
    )

    with gr.Row(equal_height=True):
        max_tokens = gr.Slider(
            minimum=10, maximum=200, value=100, step=10,
            label="Max tokens"
        )
        temperature = gr.Slider(
            minimum=0.1, maximum=1.5, value=0.7, step=0.1,
            label="Temperature (creativity)"
        )

    output = gr.Textbox(label="Generated text", lines=6, interactive=False)
    btn = gr.Button("Generate ✨", variant="primary")

    btn.click(generate, inputs=[prompt, max_tokens, temperature], outputs=output)
    prompt.submit(generate, inputs=[prompt, max_tokens, temperature], outputs=output)

    gr.Examples(
        examples=[
            ["Write a haiku about machine learning", 50, 0.8],
            ["Explain quantum computing to a 5-year-old", 150, 0.5],
            ["Give me 3 creative startup ideas", 150, 0.9],
        ],
        inputs=[prompt, max_tokens, temperature],
    )

demo.queue()
logger.info("Starting Gradio server...")
demo.launch()
