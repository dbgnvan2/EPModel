"""A stub transport for the arm's tests: answers by output schema, records every body, never touches the network.

Not a conftest: `tests/experiments/llm_agents/` imports its helpers as `from conftest import ...`, which a second
conftest on the path would shadow.
"""

import json
import re

from experiments.llm_agents.client import Response
from experiments.virtual_family.config import load_prompts


def default_turn(body, n):
    return {"thought": "t", "says": f"line {n}", "does": "stay", "aimed_at": "everyone"}


class StubTransport:
    """``turn(body, n)`` gives each agent turn's output (n counts agent calls); a returned str is sent as the raw
    text. Reflect calls keep the first reaction unless ``reflect`` is given; codings and the judge are built from the
    prompt's own pairs and turn numbers unless ``coding`` / ``judge`` override them."""

    def __init__(self, turn=default_turn, reflect=None, coding=None, judge=None, intent=None, gist=None):
        self.turn, self.reflect, self.coding, self.judge, self.intent = turn, reflect, coding, judge, intent
        self.gist = gist or (lambda label: f"gist of {label}")
        self.bodies = []

    def send(self, body):
        self.bodies.append(body)
        props = body["output_config"]["format"]["schema"]["properties"]
        user = body["messages"][0]["content"]
        if "pairs" in props:
            out = self.coding(body) if self.coding else {"pairs": [
                {"actor": a, "target": b, "acts": [{"kind": "STAY-IN-CONTACT", "intensity": 0.5, "turn": 2,
                                                    "position": False}], "held_back": []}
                for a, b in re.findall(r"(\w+) -> (\w+)", user.rsplit("\n\n", 1)[-1])]}
        elif "turns" in props:
            numbers = [int(x) for x in re.search(r"\(([\d, ]+)\)\s*$", user).group(1).split(",")]
            out = self.judge(body) if self.judge else {"turns": [{"turn": n, "in_character": True}
                                                                 for n in numbers]}
        elif "answers" in props:
            out = {"answers": [{"n": int(n), "answer": f"answer {n}"} for n in re.findall(r"^(\d+)\. ", user, re.M)]}
        elif "facts" in props:
            out = {"facts": [{"n": int(n), "contradicts": False} for n in re.findall(r"^(\d+)\. Fact", user, re.M)]}
        elif "mentions" in props:
            news = load_prompts()["agent.plant_line"]  # the judge finds the planted line, which is a scene's first
            out = {"mentions": [{"scene": m, "turn": 1} for m, rest in re.findall(
                r"Conversation (s\d+)\n(.*?)(?=\n\nConversation|\Z)", user, re.S) if news in rest]}
        elif "contact" in props:
            out = self.intent(body) if self.intent else {"contact": [], "avoid": []}
        elif "scenes" in props:
            out = {"scenes": [{"scene": x, "gist": self.gist(x)} for x in re.findall(r"^\[(s\d+)\]", user, re.M)]}
        elif "notes" in props:
            listed = re.search(r"each of these people now: ([^.]+)\.", user).group(1)
            out = {"notes": [{"person": x, "note": f"note on {x}"} for x in listed.split(", ")]}
        elif "decision" in props:
            out = self.reflect(body) if self.reflect else {"decision": "keep", "thought": "r", "says": "kept",
                                                            "does": "stay", "aimed_at": "everyone"}
        else:
            out = self.turn(body, sum(1 for b in self.bodies if _is_turn(b)))
            if isinstance(out, dict) and "held_back" in props and "held_back" not in out:
                out = {**out, "held_back": ""}
        if isinstance(out, dict) and "manner" in props:  # revision 6's fields, when a test does not set them
            out = {"manner": "", "conviction": "none", **out}
        text = out if isinstance(out, str) else json.dumps(out)
        return Response(text, {"input_tokens": 100, "output_tokens": 20}, "end_turn", None, body["model"], "req")


def _is_turn(body):
    props = body["output_config"]["format"]["schema"]["properties"]
    return "says" in props and "decision" not in props
