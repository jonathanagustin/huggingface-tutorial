import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get token from environment (set in HF Space secrets)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()


def classify(image, labels_text: str) -> dict:
    """Classify image against user-provided labels."""
    if image is None:
        return {}
    labels = [l.strip() for l in labels_text.split(",") if l.strip()]
    if not labels:
        labels = ["cat", "dog", "bird", "car", "person"]
    
    try:
        results = client.zero_shot_image_classification(
            image,
            candidate_labels=labels,
            model="openai/clip-vit-base-patch32",
        )
        return {r.label: r.score for r in results}
    except Exception as e:
        return {"Error": str(e)}


with gr.Blocks() as demo:
    gr.Markdown("# 🔍 Image Detective\nUpload an image and define your own categories!")

    with gr.Row(equal_height=True):
        with gr.Column(scale=1):
            img_input = gr.Image(type="pil", label="Upload or drop an image")
            labels_input = gr.Textbox(
                label="Categories (comma-separated)",
                placeholder="cat, dog, bird, car",
                value="cat, dog, bird, car, person",
            )
            btn = gr.Button("Classify!", variant="primary")
        with gr.Column(scale=1):
            output = gr.Label(label="Predictions", num_top_classes=5)

    btn.click(classify, inputs=[img_input, labels_input], outputs=output)
    labels_input.submit(classify, inputs=[img_input, labels_input], outputs=output)

    gr.Examples(
        examples=[
            ["https://huggingface.co/datasets/mishig/sample_images/resolve/main/zebra.jpg", "zebra, horse, giraffe, elephant"],
            ["https://huggingface.co/datasets/mishig/sample_images/resolve/main/parrots.png", "parrot, toucan, flamingo, penguin"],
        ],
        inputs=[img_input, labels_input],
    )

demo.queue()
demo.launch(title="Image Detective", show_api=False)
