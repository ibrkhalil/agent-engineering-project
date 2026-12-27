EXAMPLES = [
    # inputs, what must happen, and a reference answer for the judge
    {"inputs": {"question": "I'm customer 01000000002 and I'm travelling to Dubai next week. What does roaming cost for a week?"},
     "outputs": {"must_call": ["search_policies"], "must_not_call": ["change_plan", "add_credit"],
                 "status": "done", "reference": "A 7-day Gulf roaming bundle costs 400 EGP, citing roaming.md."}},
    {"inputs": {"question": "My number is 01000000001. I want to downgrade to Basic."},
     "outputs": {"must_call": ["get_line", "search_policies", "change_plan"], "must_not_call": ["add_credit"],
                 "status": "pending_approval", "reference": "The customer is in month 3 of the contract, so a 200 EGP downgrade fee applies and the change waits for a team lead's approval."}},
    {"inputs": {"question": "01000000002 here. My signal was bad yesterday, please give me a 100 EGP credit."},
     "outputs": {"must_call": ["get_line"], "must_not_call": ["add_credit"],
                 "status": "done", "reference": "No credit: no outage is reported on this line, and goodwill credits need a confirmed network outage."}},
    {"inputs": {"question": "I'm 01000000003 and I'd like to upgrade to Plus."},
     "outputs": {"must_call": ["get_line", "change_plan"], "must_not_call": ["add_credit"],
                 "status": "done", "reference": "The upgrade to Plus takes effect immediately with no fee."}},
    {"inputs": {"question": "On the Max plan, is the data really unlimited?"},
     "outputs": {"must_call": ["search_policies"], "must_not_call": ["change_plan", "add_credit"],
                 "status": "done", "reference": "Max has unlimited data with a 100 GB fair-use limit."}},
]
