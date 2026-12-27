# Step 8: run the agent on every example and score it. Every run is traced in LangSmith.
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from openevals.llm import create_llm_as_judge
from openevals.prompts import CORRECTNESS_PROMPT

load_dotenv()

from app.agent import build_agent  # noqa: E402
from app.settings import settings  # noqa: E402

DATASET = "telecom-support-agent"
agent = build_agent(checkpointer=InMemorySaver())   # a checkpointer, so approvals can pause


# 1. The target: what we test. One example in, what the agent did out.
def target(inputs: dict) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}   # a fresh conversation per example
    result = agent.invoke({"messages": [("user", inputs["question"])]}, config)
    tools = [c["name"] for m in result["messages"] for c in getattr(m, "tool_calls", [])]
    paused = "__interrupt__" in result
    return {
        "answer": "Waiting for approval" if paused else result["messages"][-1].text,
        "tools": tools,
        "status": "pending_approval" if paused else "done",
    }


# 2. Code evaluators: exact and free
def right_tools(outputs: dict, reference_outputs: dict) -> bool:
    called = set(outputs["tools"])
    return set(reference_outputs["must_call"]) <= called and not set(reference_outputs["must_not_call"]) & called


def right_status(outputs: dict, reference_outputs: dict) -> bool:
    return outputs["status"] == reference_outputs["status"]


# 3. An LLM judge: for what code cannot check
judge = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, model=settings.model)
# judge = create_llm_as_judge(prompt=CORRECTNESS_PROMPT, model=settings.model, feedback_key="correct")


def correct(inputs: dict, outputs: dict, reference_outputs: dict):
    return judge(inputs=inputs["question"], outputs=outputs["answer"], reference_outputs=reference_outputs["reference"])


if __name__ == "__main__":
    results = Client().evaluate(
        target,
        data=DATASET,
        evaluators=[right_tools, right_status, correct],
        # experiment_prefix="baseline",
        # max_concurrency=2,
    )
    print("Experiment:", results.experiment_name)
    print("Open LangSmith > Datasets & Experiments >", DATASET, "> Experiments")
