import os
import gradio as gr
from huggingface_hub import InferenceClient

# Get token from environment (set in HF Space secrets)
HF_TOKEN = os.environ.get("HF_TOKEN", "")
client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()


def analyze(text: str) -> tuple[str, dict]:
    """Return emoji + label and confidence scores."""
    if not text.strip():
        return "🤔 Enter some text!", {}
    
    try:
        result = client.text_classification(
            text,
            model="distilbert-base-uncased-finetuned-sst-2-english",
        )[0]
        
        label = result.label
        score = result.score
        emoji = "😊" if label == "POSITIVE" else "😞"
        return f"{emoji} {label} ({score:.1%})", {label: score, "OTHER": 1 - score}
    except Exception as e:
        return f"❌ Error: {e}", {}


with gr.Blocks() as demo:
    gr.Markdown("# 🎭 Sentiment Explorer\nType anything and see if it's positive or negative!")

    inp = gr.Textbox(
        label="Your text",
        placeholder="I absolutely love learning about AI!",
        lines=3,
        autofocus=True,
    )

    with gr.Row(equal_height=True):
        result_label = gr.Textbox(label="Verdict", interactive=False)
        confidence = gr.Label(label="Confidence")

    btn = gr.Button("Analyze", variant="primary")
    btn.click(analyze, inputs=inp, outputs=[result_label, confidence])
    inp.submit(analyze, inputs=inp, outputs=[result_label, confidence])

    gr.Examples(
        examples=[
            ["This tutorial is amazing and super helpful!"],
            ["I'm frustrated, nothing works today."],
            ["The weather is okay, I guess."],
        ],
        inputs=inp,
    )

demo.queue()
demo.launch(title="Sentiment Explorer", show_api=False)
