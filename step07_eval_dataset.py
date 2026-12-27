# Step 7: put the test cases in a LangSmith dataset. Each example: inputs and what must happen.
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

from evals.dataset import EXAMPLES  # noqa: E402

DATASET = "telecom-support-agent"
client = Client()

if client.has_dataset(dataset_name=DATASET):
    dataset = client.read_dataset(dataset_name=DATASET)
    existing_questions = {ex.inputs.get("question") for ex in client.list_examples(dataset_id=dataset.id)}
    missing = [ex for ex in EXAMPLES if ex["inputs"]["question"] not in existing_questions]
    if missing:
        client.create_examples(dataset_id=dataset.id, examples=missing)
        print(f"Added {len(missing)} new example(s) to '{DATASET}'")
    else:
        print(f"Dataset '{DATASET}' is already up to date ({len(existing_questions)} examples)")
else:
    dataset = client.create_dataset(DATASET)
    # dataset = client.create_dataset(DATASET, description="Telecom support agent: policies, plan changes, credits")
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created '{DATASET}' with {len(EXAMPLES)} examples")

print("Open LangSmith > Datasets & Experiments >", DATASET)
