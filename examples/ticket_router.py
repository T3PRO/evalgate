"""The app under test: sorts support tickets. Set ROUTER_VERSION=2 to try a careless rewrite."""

import json
import os

RULES = {
    "billing": ("invoice", "charged", "refund", "payment", "price"),
    "account": ("password", "log in", "login", "email address", "locked"),
    "bug": ("crash", "error", "broken", "freezes", "blank"),
}
CARELESS = {**RULES, "account": ("password",), "bug": ("crash", "error")}


def route(system: str, prompt: str) -> str:
    rules = CARELESS if os.environ.get("ROUTER_VERSION") == "2" else RULES
    text = prompt.lower()
    label = next((name for name, words in rules.items() if any(w in text for w in words)), "other")
    return json.dumps({"label": label, "urgent": "urgent" in text or "asap" in text})
