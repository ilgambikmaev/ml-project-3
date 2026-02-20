import time
from transformers import pipeline
from langfuse import Langfuse

# 🔐 ТВОИ КЛЮЧИ
LANGFUSE_SECRET_KEY = "sk-lf-..."
LANGFUSE_PUBLIC_KEY = "pk-lf-..."
LANGFUSE_BASE_URL = "https://cloud.langfuse.com"

langfuse = Langfuse(
    public_key=LANGFUSE_PUBLIC_KEY,
    secret_key=LANGFUSE_SECRET_KEY,
    host=LANGFUSE_BASE_URL
)

llm = pipeline("text-generation", model="distilgpt2")

SYSTEM_PROMPT = """
You are an AI assistant for an e-commerce platform.
You help users choose products and answer product-related questions.
Be concise and professional.
"""

def run_agent(user_input: str):
    start_time = time.time()

    trace = langfuse.trace(
        name="ecommerce-agent",
        input=user_input
    )

    full_prompt = SYSTEM_PROMPT + "\nUser: " + user_input + "\nAssistant:"

    generation = trace.generation(
        name="llm-generation",
        model="distilgpt2",
        input=full_prompt
    )

    result = llm(
        full_prompt,
        max_length=150,
        do_sample=True,
        temperature=0.7
    )

    response_text = result[0]["generated_text"]

    generation.end(output=response_text)

    latency = time.time() - start_time

    trace.update(
        output=response_text,
        metadata={"latency": latency}
    )

    return {
        "response": response_text,
        "latency": latency
    }
