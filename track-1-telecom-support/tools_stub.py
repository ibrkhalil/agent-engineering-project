"""Track 1 tools. Implement them over data/lines.json. Keep the docstrings: the model reads them.

PII note: these tools look up lines by phone number, so remove the eg_mobile rule from
PII_GUARDRAILS in app/agent.py. Otherwise the number is redacted before the model sees it."""
from langchain.tools import tool


@tool
def get_line(phone: str) -> str:
    """Look up a customer's line by phone number: name, plan, months in contract, roaming, outages."""
    raise NotImplementedError


@tool
def change_plan(phone: str, new_plan: str, fee_egp: float) -> str:
    """Change a customer's plan. fee_egp is the fee the policy says applies (0 if none).
    NEEDS APPROVAL when fee_egp > 0."""
    raise NotImplementedError


@tool
def add_credit(phone: str, amount_egp: float, reason: str) -> str:
    """Add a goodwill credit to the customer's next bill. NEEDS APPROVAL above 200 EGP."""
    raise NotImplementedError
