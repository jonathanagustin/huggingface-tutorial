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

logger.info(f"HF_TOKEN configured: {bool(HF_TOKEN)}")

client = InferenceClient(token=HF_TOKEN) if HF_TOKEN else InferenceClient()
logger.info("InferenceClient initialized")

# Council of AI advisors
COUNCIL = {
    "🧠 The Analyst": {
        "model": os.environ.get("ANALYST_MODEL", "Qwen/Qwen2.5-72B-Instruct"),
        "persona": "You are a logical analyst. Give data-driven, analytical responses.",
    },
    "🎨 The Creative": {
        "model": os.environ.get("CREATIVE_MODEL", "HuggingFaceH4/zephyr-7b-beta"),
        "persona": "You are a creative thinker. Give imaginative, outside-the-box responses.",
    },
    "⚖️ The Pragmatist": {
        "model": os.environ.get("PRAGMATIST_MODEL", "meta-llama/Llama-3.2-3B-Instruct"),
        "persona": "You are a practical advisor. Give realistic, actionable responses.",
    },
}
logger.info(f"Council assembled: {list(COUNCIL.keys())}")


def query_advisor(name: str, config: dict, question: str) -> str:
    """Query a single AI advisor."""
    try:
        logger.info(f"Consulting {name}...")
        response = client.chat.completions.create(
            model=config["model"],
            messages=[
                {"role": "system", "content": config["persona"]},
                {"role": "user", "content": question},
            ],
            max_tokens=250,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"Error with {name}: {e}")
        return f"❌ {name} unavailable: {e}"


def synthesize_consensus(responses: dict, question: str) -> str:
    """Have one model synthesize the council's opinions."""
    try:
        council_input = "\n\n".join([
            f"{name}:\n{response}" for name, response in responses.items()
        ])
        
        prompt = f"""You are a wise moderator. The question was: "{question}"

Here are the council's perspectives:

{council_input}

Synthesize these viewpoints into a balanced conclusion. What's the consensus? Where do they agree or disagree?"""
        
        logger.info("Synthesizing consensus...")
        response = client.chat.completions.create(
            model=COUNCIL["🧠 The Analyst"]["model"],
            messages=[{"role": "user", "content": prompt}],
            max_tokens=300,
        )
        return response.choices[0].message.content
    except Exception as e:
        logger.error(f"Synthesis error: {e}")
        return f"❌ Synthesis error: {e}"


def consult_council(question: str) -> tuple:
    """Consult all advisors and synthesize."""
    logger.info(f"consult_council() called | question_len={len(question)}")
    
    if not question.strip():
        empty = "Ask the council a question!"
        return (empty, empty, empty, empty)
    
    # Query each advisor
    responses = {}
    results = []
    for name, config in COUNCIL.items():
        response = query_advisor(name, config, question)
        responses[name] = response
        results.append(response)
    
    # Synthesize consensus
    consensus = synthesize_consensus(responses, question)
    results.append(consensus)
    
    return tuple(results)


logger.info("Building Gradio interface...")

with gr.Blocks(title="AI Council") as demo:
    gr.Markdown("""# 🏛️ AI Council
Ask a question and get perspectives from multiple AI advisors!

*Each advisor has a different thinking style. A final synthesis combines their wisdom.*
""")

    question = gr.Textbox(
        label="Your question for the council",
        placeholder="Should I learn Python or JavaScript first?",
        lines=2,
        autofocus=True,
    )
    
    btn = gr.Button("🏛️ Convene the Council!", variant="primary", size="lg")
    
    with gr.Row(equal_height=True):
        analyst_out = gr.Textbox(label="🧠 The Analyst", lines=8, interactive=False)
        creative_out = gr.Textbox(label="🎨 The Creative", lines=8, interactive=False)
        pragmatist_out = gr.Textbox(label="⚖️ The Pragmatist", lines=8, interactive=False)
    
    consensus_out = gr.Textbox(label="📜 Council Consensus", lines=6, interactive=False)
    
    btn.click(
        consult_council,
        inputs=[question],
        outputs=[analyst_out, creative_out, pragmatist_out, consensus_out]
    )
    question.submit(
        consult_council,
        inputs=[question],
        outputs=[analyst_out, creative_out, pragmatist_out, consensus_out]
    )

    gr.Examples(
        examples=[
            ["Should I start a business or get a job first?"],
            ["What's the best way to learn machine learning?"],
            ["Is remote work better than office work?"],
            ["How do I overcome procrastination?"],
        ],
        inputs=[question],
    )

demo.queue()
logger.info("Starting Gradio server...")
demo.launch()

