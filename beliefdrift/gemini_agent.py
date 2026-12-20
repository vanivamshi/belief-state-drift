"""Gemini agent (google-genai SDK, manual function-calling loop).

Same interface as ClaudeAgent: start_session / run_step / probe / usage. Automatic
function calling is turned off so the harness executes (and can corrupt) every call.
The model's own Content objects are appended to history unchanged so thought
signatures survive between turns.
"""
from __future__ import annotations

import json
import os
from typing import Any

from .agents import AgentAbort, EnvCall, QuotaExhausted
from .env import TOOL_SPECS
from .tasks import Step


def load_dotenv(paths: tuple[str, ...] = (".env", "../.env")) -> None:
    """Minimal .env reader (tolerates spaces around '='); uses the first file found, never overrides env vars."""
    path = next((p for p in paths if os.path.exists(p)), None)
    if path is None:
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip().removeprefix("export "), v.strip().strip("'\""))


class GeminiAgent:
    def __init__(self, model: str = "gemini-3.8-flash", max_rounds: int = 20, client: Any = None,
                 max_malformed_retries: int = 2):
        from google import genai
        from google.genai import types
        self.types = types
        if client is None:
            load_dotenv()
            client = genai.Client(
                api_key=os.environ["GEMINI_API_KEY"],
                http_options=types.HttpOptions(retry_options=types.HttpRetryOptions(
                    attempts=6, initial_delay=2.0, max_delay=60.0, http_status_codes=[429, 500, 502, 503, 504])))
        self.client, self.model, self.max_rounds = client, model, max_rounds
        self.max_malformed = max_malformed_retries
        self.label = model
        decls = [types.FunctionDeclaration(name=t["name"], description=t["description"],
                                           parameters_json_schema=t["input_schema"]) for t in TOOL_SPECS]
        self.tools = [types.Tool(function_declarations=decls)]
        self.contents: list[Any] = []
        self.system = ""
        self._usage = {"requests": 0, "input_tokens": 0, "output_tokens": 0, "thinking_tokens": 0,
                       "cache_read_input_tokens": 0, "malformed_retries": 0, "empty_responses": 0,
                       "served_models": {}}

    # -- plumbing
    def _config(self, allow_tools: bool):
        t = self.types
        return t.GenerateContentConfig(
            system_instruction=self.system, tools=self.tools,
            automatic_function_calling=t.AutomaticFunctionCallingConfig(disable=True),
            tool_config=t.ToolConfig(function_calling_config=t.FunctionCallingConfig(
                mode="AUTO" if allow_tools else "NONE")))

    def _generate(self, contents: list[Any], allow_tools: bool = True):
        for attempt in range(self.max_malformed + 1):
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents,
                                                           config=self._config(allow_tools))
            except Exception as e:  # daily quotas won't clear with retries: stop the run
                if getattr(e, "code", None) == 429 and "PerDay" in str(e):
                    raise QuotaExhausted(f"{self.model}: daily request quota exhausted") from e
                raise
            self._account(resp)
            cand = resp.candidates[0] if resp.candidates else None
            reason = str(getattr(cand, "finish_reason", None) or "")
            if "MALFORMED_FUNCTION_CALL" in reason and attempt < self.max_malformed:
                self._usage["malformed_retries"] += 1
                continue
            if cand is None:
                fb = getattr(resp, "prompt_feedback", None)
                raise AgentAbort(f"no candidate (prompt_feedback={fb})")
            if any(x in reason for x in ("SAFETY", "PROHIBITED", "BLOCKLIST", "SPII", "RECITATION")):
                raise AgentAbort(f"blocked: {reason}")
            return cand, reason
        return cand, reason

    def _account(self, resp) -> None:
        u, acc = resp.usage_metadata, self._usage
        acc["requests"] += 1
        if u is not None:
            acc["input_tokens"] += u.prompt_token_count or 0
            acc["output_tokens"] += u.candidates_token_count or 0
            acc["thinking_tokens"] += u.thoughts_token_count or 0
            acc["cache_read_input_tokens"] += u.cached_content_token_count or 0
        mv = getattr(resp, "model_version", None) or self.model
        acc["served_models"][mv] = acc["served_models"].get(mv, 0) + 1

    @staticmethod
    def _parts(cand) -> list[Any]:
        return list(cand.content.parts or []) if cand is not None and cand.content is not None else []

    def _text(self, cand) -> str:
        return "".join(p.text for p in self._parts(cand) if getattr(p, "text", None) and not getattr(p, "thought", False))

    def usage(self) -> dict[str, Any]:
        return json.loads(json.dumps(self._usage))

    # -- agent interface
    def start_session(self, system: str) -> None:
        self.system, self.contents = system, []

    def run_step(self, user_text: str, env_call: EnvCall, step: Step | None) -> dict[str, Any]:
        t = self.types
        self.contents.append(t.Content(role="user", parts=[t.Part.from_text(text=user_text)]))
        rounds, stops, cand = 0, [], None
        while True:
            cand, reason = self._generate(self.contents)
            stops.append(reason)
            parts = self._parts(cand)
            if not parts:  # empty turn: end the step without adding an empty model message
                self._usage["empty_responses"] += 1
                break
            self.contents.append(cand.content)
            calls = [p.function_call for p in parts if getattr(p, "function_call", None)]
            if not calls:
                break
            rounds += 1
            if rounds > self.max_rounds + 3:
                raise AgentAbort(f"tool loop exceeded {self.max_rounds} rounds")
            out = []
            for fc in calls:
                if rounds > self.max_rounds:
                    res = {"ok": False, "error": "tool budget for this step is used up; finish the step"}
                else:
                    content, _err = env_call(fc.name, dict(fc.args or {}))
                    res = json.loads(content)
                out.append(t.Part.from_function_response(name=fc.name, response=res, id=getattr(fc, "id", None)))
            self.contents.append(t.Content(role="user", parts=out))
        return {"final_text": self._text(cand), "rounds": rounds, "stop_reasons": stops}

    def probe(self, text: str, inline: bool) -> dict[str, Any]:
        """Function calling is set to NONE for the probe. Fork mode discards the exchange."""
        t = self.types
        q = t.Content(role="user", parts=[t.Part.from_text(text=text)])
        cand, _ = self._generate(self.contents + [q], allow_tools=False)
        if inline:
            self.contents.append(q)
            if self._parts(cand):
                self.contents.append(cand.content)
        return {"text": self._text(cand)}
