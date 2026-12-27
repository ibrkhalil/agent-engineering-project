# Step 9: change one thing, run the same evals again, and compare the two experiments in LangSmith.
from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import HumanInTheLoopMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langsmith import Client

load_dotenv()

import step08_run_evals as step8  # noqa: E402
from app.agent import APPROVALS, SYSTEM_PROMPT, TOOLS, model  # noqa: E402

# The change under test: drop the rule that makes the agent check the policy before refunding
NEW_PROMPT = SYSTEM_PROMPT.replace(
    "Before calling change_plan, search the plans policy and set fee_egp from it. ", ""
)

# Swap the agent that step 8's target calls, keep everything else the same
step8.agent = create_agent(
    model=model,
    tools=TOOLS,
    system_prompt=NEW_PROMPT,
    middleware=[HumanInTheLoopMiddleware(APPROVALS)],
    checkpointer=InMemorySaver(),
)

results = Client().evaluate(
    step8.target,
    data=step8.DATASET,
    evaluators=[step8.right_tools, step8.right_status, step8.right_language, step8.correct],
    # experiment_prefix="no-policy-check",
)
print("Experiment:", results.experiment_name)
print("In LangSmith: select both experiments > Compare")
