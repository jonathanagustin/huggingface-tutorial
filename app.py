import datetime
import gradio as gr


def generate_response(name: str, temperature: float, mood: str) -> str:
    """Craft a friendly message using the provided inputs."""
    safe_name = name.strip() if name else "there"
    safe_mood = mood.lower() if mood else "curious"
    timestamp = datetime.datetime.now().strftime("%H:%M:%S")
    return (
        f"Hi {safe_name}!\n"
        f"You mentioned you're feeling {safe_mood}.\n"
        f"Creativity level is set to {temperature:.1f}.\n"
        f"Generated at {timestamp}."
    )


with gr.Blocks(title="Gradio 6 Starter") as demo:
    gr.Markdown("# Gradio 6 Starter\nA minimal Gradio 6 app you can extend.")

    with gr.Row():
        name = gr.Textbox(label="Name", placeholder="Ada Lovelace")
        mood = gr.Dropdown(
            ["Happy", "Curious", "Focused", "Tired"],
            value="Curious",
            label="Mood",
        )

    temperature = gr.Slider(
        minimum=0.0,
        maximum=1.0,
        value=0.35,
        step=0.05,
        label="Creativity",
    )

    output = gr.Textbox(label="Response", lines=4)
    submit = gr.Button("Generate")

    submit.click(generate_response, inputs=[name, temperature, mood], outputs=output)

    gr.Examples(
        examples=[
            ["Ada", 0.2, "Focused"],
            ["Linus", 0.7, "Happy"],
            ["Grace", 0.5, "Curious"],
        ],
        inputs=[name, temperature, mood],
        label="Try these",
    )

demo.queue()

if __name__ == "__main__":
    demo.launch()

