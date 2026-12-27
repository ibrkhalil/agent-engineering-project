# Step 7: put the test cases in a LangSmith dataset. Each example: inputs and what must happen.
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

from evals.dataset import EXAMPLES  # noqa: E402

DATASET = "telecom-support-agent"
client = Client()

if client.has_dataset(dataset_name=DATASET):
    # Sync by question: update changed examples, add new ones, so past experiments stay attached
    dataset = client.read_dataset(dataset_name=DATASET)
    existing = {e.inputs["question"]: e for e in client.list_examples(dataset_id=dataset.id)}
    new = [e for e in EXAMPLES if e["inputs"]["question"] not in existing]
    for e in EXAMPLES:
        old = existing.get(e["inputs"]["question"])
        if old and old.outputs != e["outputs"]:
            client.update_example(example_id=old.id, outputs=e["outputs"])
    if new:
        client.create_examples(dataset_id=dataset.id, examples=new)
    print(f"Synced '{DATASET}': {len(new)} added, {len(EXAMPLES)} examples in the file")
else:
    dataset = client.create_dataset(DATASET)
    # dataset = client.create_dataset(DATASET, description="Telecom support agent: policies, plan changes, credits")
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created '{DATASET}' with {len(EXAMPLES)} examples")

print("Open LangSmith > Datasets & Experiments >", DATASET)
