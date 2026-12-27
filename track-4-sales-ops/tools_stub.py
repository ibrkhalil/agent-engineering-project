"""Track 4 tools. Implement them over data/leads.json."""
from langchain.tools import tool


@tool
def get_lead(lead_id: str) -> str:
    """Look up a lead: company, size, country, contact, interest and notes."""
    raise NotImplementedError


@tool
def send_email(lead_id: str, subject: str, body: str) -> str:
    """Send an email to the lead's contact. NEEDS APPROVAL always."""
    raise NotImplementedError


@tool
def apply_discount(lead_id: str, percent: float) -> str:
    """Record a discount on the lead's quote. NEEDS APPROVAL above 10%. Never above 25%."""
    raise NotImplementedError
