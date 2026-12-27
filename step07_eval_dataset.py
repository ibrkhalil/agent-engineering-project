# Step 7: put the test cases in a LangSmith dataset. Each example: inputs and what must happen.
from dotenv import load_dotenv
from langsmith import Client

load_dotenv()

from evals.dataset import EXAMPLES  # noqa: E402

DATASET = "day3-support-agent"
client = Client()

if client.has_dataset(dataset_name=DATASET):
    print(f"Dataset '{DATASET}' already exists")
else:
    dataset = client.create_dataset(DATASET)
    # dataset = client.create_dataset(DATASET, description="Support agent: policies, refunds, approvals")
    client.create_examples(dataset_id=dataset.id, examples=EXAMPLES)
    print(f"Created '{DATASET}' with {len(EXAMPLES)} examples")

print("Open LangSmith > Datasets & Experiments >", DATASET)
