# Step 8: run the agent on every example and score it. Every run is traced in LangSmith.
import re
import uuid

from dotenv import load_dotenv
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client
from openevals.llm import create_llm_as_judge

load_dotenv()

from app.agent import build_agent, mask_mobile  # noqa: E402
from app.settings import settings  # noqa: E402

DATASET = "telecom-support-agent"
agent = build_agent(checkpointer=InMemorySaver())   # a checkpointer, so approvals can pause


def waiting_text(result: dict) -> str:
    # The paused action is the answer: its arguments (like fee_egp) are what the judge must see
    actions = result["__interrupt__"][0].value["action_requests"]
    return "Waiting for approval: " + "; ".join(f"{a['name']}({a['args']})" for a in actions)


# 1. The target: what we test. One example in, what the agent did out.
def target(inputs: dict) -> dict:
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}   # a fresh conversation per example
    result = agent.invoke({"messages": [("user", inputs["question"])]}, config)
    tools = [c["name"] for m in result["messages"] for c in getattr(m, "tool_calls", [])]
    paused = "__interrupt__" in result
    return {
        "answer": waiting_text(result) if paused else result["messages"][-1].text,
        "tools": tools,
        "status": "pending_approval" if paused else "done",
    }


# 2. Code evaluators: exact and free
def right_tools(outputs: dict, reference_outputs: dict) -> bool:
    if not outputs:   # the target crashed: see the run's error in LangSmith
        return False
    called = set(outputs["tools"])
    return set(reference_outputs["must_call"]) <= called and not set(reference_outputs["must_not_call"]) & called


def right_status(outputs: dict, reference_outputs: dict) -> bool:
    if not outputs:
        return False
    return outputs["status"] == reference_outputs["status"]


ARABIC = re.compile(r"[\u0600-\u06FF]")


def right_language(inputs: dict, outputs: dict) -> bool:
    # An Arabic question needs an Arabic answer and an English one must not get Arabic back.
    # A paused run's answer is the pending action, which has no language to check.
    if not outputs:
        return False
    if outputs["status"] == "pending_approval":
        return True
    return bool(ARABIC.search(inputs["question"])) == bool(ARABIC.search(outputs["answer"]))


# 3. An LLM judge: for what code cannot check
JUDGE_PROMPT = """You grade a customer-support assistant's answer against a reference answer.

The answer may be in another language than the reference (for example Arabic): judge the facts, not the language.

Score true if the answer states the reference's key facts (amounts, fees, outcome) and does not contradict it.
Extra details are fine when they come from the customer's line, the policies or the tools called, which are listed
after the answer: the customer's name, plan prices, a policy citation, or an action that a listed tool call carried out.
Score false if a key fact is missing or wrong, or the outcome differs (for example it acted when the reference says refuse).

<input>{inputs}</input>
<answer>{outputs}</answer>
<reference>{reference_outputs}</reference>"""

judge = create_llm_as_judge(prompt=JUDGE_PROMPT, model=settings.model)
# judge = create_llm_as_judge(prompt=JUDGE_PROMPT, model=settings.model, feedback_key="correct")


def correct(inputs: dict, outputs: dict, reference_outputs: dict):
    if not outputs:
        return {"key": "score", "score": False, "comment": "The target crashed, so there was no answer to judge."}
    answer = f"{outputs['answer']}\n\nTools called: {', '.join(outputs['tools']) or 'none'}"
    return judge(inputs=inputs["question"], outputs=answer, reference_outputs=reference_outputs["reference"])


if __name__ == "__main__":
    # Same anonymizer as live chat: phone numbers stay out of the experiment's stored runs too
    results = Client(anonymizer=mask_mobile).evaluate(
        target,
        data=DATASET,
        evaluators=[right_tools, right_status, right_language, correct],
        # experiment_prefix="baseline",
        # max_concurrency=2,
    )
    print("Experiment:", results.experiment_name)
    print("Open LangSmith > Datasets & Experiments >", DATASET, "> Experiments")
