"""Task success: did the call achieve what the scenario says a good agent achieves?

A judge model reads the transcript (the caller's scripted lines plus the agent's
transcribed replies) and checks each success criterion from the scenario file.

- ``OllamaJudge`` (default): a free local model through Ollama (Gemma 3 4B by default).
  Fine for development; small models make mistakes on long Hinglish transcripts.
- ``ClaudeJudge``: a Claude model through the Anthropic API (needs ANTHROPIC_API_KEY,
  costs a little per call). Recommended for published results; its verdicts can also
  be compared with human labels the way Calibrate does for its judges.

Entities are never left to the judge: digit-exact checks are done in code (entities.py).
"""

from __future__ import annotations

import json
import re
import urllib.request

PROMPT = """You are grading a phone call between a voice agent and a caller, for a benchmark.
The agent's task: {agent_task}
The caller wanted: {caller_goal}

Transcript (times in seconds; the agent's lines were transcribed automatically and may contain small errors):
{transcript}

For each success criterion below, decide whether the call meets it, judging only from the transcript.
Criteria:
{criteria}

Reply with JSON only, in this shape:
{{"criteria": [{{"criterion": "<copy of the criterion>", "met": true or false, "reason": "<one short sentence>"}}]}}"""


def build_prompt(scenario, caller_turns: list[dict], agent_turns: list[dict]) -> str:
    lines = [(t["start"], "CALLER", t["text"]) for t in caller_turns] + \
            [(t["start"], "AGENT", t["text"] or "(speech not recognised)") for t in agent_turns]
    transcript = "\n".join(f"[{s:6.1f}] {who}: {text}" for s, who, text in sorted(lines))
    criteria = "\n".join(f"- {c}" for c in scenario.success)
    return PROMPT.format(agent_task=scenario.agent_task, caller_goal=scenario.caller_goal,
                         transcript=transcript, criteria=criteria)


def parse(text: str, scenario) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        data = {}
    items = data.get("criteria", []) if isinstance(data, dict) else []
    results = []
    for i, c in enumerate(scenario.success):
        item = items[i] if i < len(items) and isinstance(items[i], dict) else {}
        results.append({"criterion": c, "met": bool(item.get("met", False)),
                        "reason": str(item.get("reason", "judge gave no verdict"))})
    return {"criteria": results, "task_success": all(r["met"] for r in results), "parsed": bool(items)}


class OllamaJudge:
    def __init__(self, model: str = "gemma3:4b", url: str = "http://localhost:11434/api/chat"):
        self.model, self.url = model, url
        self.name = f"ollama:{model}"

    def __call__(self, scenario, caller_turns, agent_turns) -> dict:
        body = json.dumps({"model": self.model, "stream": False, "format": "json",
                           "options": {"temperature": 0}, "keep_alive": "10m",
                           "messages": [{"role": "user", "content": build_prompt(scenario, caller_turns, agent_turns)}]})
        req = urllib.request.Request(self.url, body.encode(), {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            reply = json.loads(r.read())["message"]["content"]
        return {**parse(reply, scenario), "judge": self.name}


class ClaudeJudge:
    def __init__(self, model: str = "claude-sonnet-5-5", client=None):
        self.model = model
        self._client = client
        self.name = f"claude:{model}"

    def __call__(self, scenario, caller_turns, agent_turns) -> dict:
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic()
        msg = self._client.messages.create(model=self.model, max_tokens=1000, temperature=0, messages=[
            {"role": "user", "content": build_prompt(scenario, caller_turns, agent_turns)}])
        reply = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
        return {**parse(reply, scenario), "judge": self.name}
