# Step 1: response cache. The same request twice: the second answer comes from memory.
import time

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

load_dotenv()

from app.settings import settings  # noqa: E402

set_llm_cache(InMemoryCache())          # every model call now checks the cache first
model = init_chat_model(settings.model)

questions = [
    "In one sentence, what is a refund policy?",
    "In one sentence, what is a refund policy?",    # exact same text: a cache hit
    "In one sentence, what's a refund policy?",     # one word changed: a miss
]

for question in questions:
    start = time.perf_counter()
    reply = model.invoke(question)
    print(f"{time.perf_counter() - start:5.2f}s  {question}")
    print("       ", reply.content[:80])
