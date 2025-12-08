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

# Environment variables
HF_TOKEN = os.environ.get("HF_TOKEN", "")
MODEL_ID = os.environ.get("MODEL_ID", "black-forest-labs/FLUX.1-schnell")

logger.info(f"HF_TOKEN configured: {bool(HF_TOKEN)}")
logger.info(f"MODEL_ID: {MODEL_ID}")

client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()
logger.info("InferenceClient initialized")


def generate_image(prompt: str, seed: int, randomize_seed: bool):
    """Generate an image from a text prompt."""
    logger.info(f"generate_image() called | prompt_len={len(prompt)} | seed={seed}")
    
    if not prompt.strip():
        logger.warning("Empty prompt received")
        return None, seed
    
    import random
    if randomize_seed:
        seed = random.randint(0, 2**32 - 1)
        logger.info(f"Randomized seed: {seed}")
    
    try:
        logger.info(f"Calling text_to_image | model={MODEL_ID}")
        image = client.text_to_image(
            prompt,
            model=MODEL_ID,
        )
        logger.info("Image generated successfully")
        return image, seed
    except Exception as e:
        logger.error(f"API error: {e}")
        return None, seed


logger.info("Building Gradio interface...")

with gr.Blocks(title="FLUX Artist") as demo:
    gr.Markdown("""# 🎨 FLUX Artist
Generate stunning images with FLUX.1 Schnell!

*Powered by Black Forest Labs via HuggingFace Inference API.*
""")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            prompt = gr.Textbox(
                label="Describe your image",
                placeholder="A majestic dragon flying over a cyberpunk city at sunset...",
                lines=3,
                autofocus=True,
            )
            
            with gr.Row():
                seed = gr.Number(label="Seed", value=42, precision=0)
                randomize = gr.Checkbox(label="Randomize seed", value=True)
            
            btn = gr.Button("🎨 Generate!", variant="primary", size="lg")
        
        with gr.Column(scale=1):
            output_image = gr.Image(label="Generated Image", type="pil")
    
    btn.click(generate_image, inputs=[prompt, seed, randomize], outputs=[output_image, seed])
    prompt.submit(generate_image, inputs=[prompt, seed, randomize], outputs=[output_image, seed])

    gr.Examples(
        examples=[
            ["A cat astronaut floating in space with Earth in the background, digital art", 42, True],
            ["Steampunk robot playing chess in a Victorian library, detailed illustration", 123, True],
            ["Underwater city with bioluminescent buildings, fantasy concept art", 456, True],
            ["A cozy cabin in a snowy forest at night, warm lighting from windows", 789, True],
        ],
        inputs=[prompt, seed, randomize],
    )

demo.queue()
logger.info("Starting Gradio server...")
demo.launch()


