# Step 2: managing the cache. Size limit, clearing, and switching it off for one model.
import time

from dotenv import load_dotenv
from langchain.chat_models import init_chat_model
from langchain_core.caches import InMemoryCache
from langchain_core.globals import set_llm_cache

load_dotenv()

from app.settings import settings  # noqa: E402

cache = InMemoryCache()
# cache = InMemoryCache(maxsize=1000)   # keep at most 1,000 answers, the oldest go first
set_llm_cache(cache)

model = init_chat_model(settings.model)
fresh_model = init_chat_model(settings.model, cache=False)   # never cached: line details, prices, personal data


def ask(label, chat_model, question):
    start = time.perf_counter()
    chat_model.invoke(question)
    print(f"{label:<22} {time.perf_counter() - start:5.2f}s")


question = "List the three Example Mobile policy areas in one line."

ask("1. first call (miss)", model, question)
ask("2. second call (hit)", model, question)
print("   answers in the cache:", len(cache._cache))   # peek inside: a private dict, fine for a demo

cache.clear()   # the policies changed: old answers must go
print("   after clear():", len(cache._cache))
ask("3. after clear (miss)", model, question)

ask("4. cache=False model", fresh_model, question)
ask("5. cache=False again", fresh_model, question)   # still slow: it never reads the cache
