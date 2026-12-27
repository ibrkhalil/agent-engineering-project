# Step 3: provider prompt caching. A long, unchanged system prompt is cached by the provider.
# Anthropic (also through OpenRouter) needs the cache_control marker; OpenAI models cache by themselves;
# Ollama keeps the prompt in memory while the model stays loaded, so only the time drops.
import time
from pathlib import Path

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()

from app.settings import settings  # noqa: E402

handbook = Path("data/handbook.md").read_text()   # about 5,000 tokens, the same on every call
model = init_chat_model(settings.model)

system = {
    "role": "system",
    "content": [{"type": "text", "text": handbook, "cache_control": {"type": "ephemeral"}}],
}

questions = [
    "How much is the Nile Smart watch before VAT?",
    "Is water damage covered by the warranty?",   # a different question, the same prefix
]

for question in questions:
    start = time.perf_counter()
    reply = model.invoke([system, {"role": "user", "content": question}])
    usage = reply.usage_metadata or {}
    details = usage.get("input_token_details", {})
    print(f"{time.perf_counter() - start:5.2f}s  input={usage.get('input_tokens')}  "
          f"cache_write={details.get('cache_creation') or 0}  cache_read={details.get('cache_read') or 0}")
    print("       ", reply.content[:80])
