import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get token from environment (set in HF Space secrets)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()


def caption_image(image):
    """Generate a caption for the image."""
    if image is None:
        return "📷 Upload an image first!"
    
    try:
        result = client.image_to_text(
            image,
            model="Salesforce/blip-image-captioning-base",
        )
        return result.generated_text
    except Exception as e:
        return f"❌ Error: {e}"


def answer_question(image, question: str):
    """Answer a question about the image."""
    if image is None:
        return "📷 Upload an image first!"
    if not question.strip():
        return "❓ Ask a question!"
    
    try:
        result = client.visual_question_answering(
            image=image,
            question=question,
            model="dandelin/vilt-b32-finetuned-vqa",
        )
        top = result[0]
        return f"🤖 {top.answer} (confidence: {top.score:.1%})"
    except Exception as e:
        return f"❌ Error: {e}"


with gr.Blocks() as demo:
    gr.Markdown("# 👁️ Vision Chat\nUpload an image, get a caption, and ask questions about it!")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            img = gr.Image(type="pil", label="📷 Your Image")
            caption_btn = gr.Button("✨ Generate Caption", variant="primary")

        with gr.Column(scale=1):
            caption_out = gr.Textbox(label="Caption", lines=2, interactive=False)
            question = gr.Textbox(label="❓ Ask a question", placeholder="What color is the animal?")
            ask_btn = gr.Button("Ask", variant="secondary")
            answer_out = gr.Textbox(label="Answer", lines=2, interactive=False)

    caption_btn.click(caption_image, inputs=img, outputs=caption_out)
    ask_btn.click(answer_question, inputs=[img, question], outputs=answer_out)
    question.submit(answer_question, inputs=[img, question], outputs=answer_out)

    gr.Examples(
        examples=[
            ["https://huggingface.co/datasets/mishig/sample_images/resolve/main/zebra.jpg", "What animal is this?"],
            ["https://huggingface.co/datasets/mishig/sample_images/resolve/main/parrots.png", "How many birds?"],
        ],
        inputs=[img, question],
    )

demo.queue()
demo.launch(title="Vision Chat", show_api=False)
