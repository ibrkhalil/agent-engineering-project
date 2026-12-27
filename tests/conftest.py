import os

# app.settings requires MODEL even for tests that never call a model.
os.environ.setdefault("MODEL", "openai:gpt-4.1-mini")
