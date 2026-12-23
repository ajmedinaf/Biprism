"""Black-box backend for an OpenAI-compatible chat endpoint. Standard library only.

It declares ``generate`` and, when the server returns token log-probabilities, ``logprobs``. It
never declares ``hidden_states``, so every analysis on it leaves the internal probe out.
"""

from __future__ import annotations

import json
import math
import os
import urllib.error
import urllib.request
from collections.abc import Callable
from typing import Any
from urllib.parse import urlsplit

from biprism.runner.config import RunnerError

LOCAL = {"localhost", "127.0.0.1", "::1"}


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    """A redirect would send the prompts and the key to a host that the user did not name."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


_OPENER = urllib.request.build_opener(_NoRedirect)


def _post(url: str, payload: dict, headers: dict[str, str], timeout: float) -> dict:
    data = json.dumps(payload).encode("utf-8")
    request = urllib.request.Request(url, data=data, headers=headers, method="POST")
    try:
        with _OPENER.open(request, timeout=timeout) as response:
            return json.loads(response.read())
    except urllib.error.HTTPError as error:
        raise RunnerError(f"endpoint returned HTTP {error.code}") from error
    except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as error:
        raise RunnerError(f"endpoint call failed: {type(error).__name__}") from error


class EndpointGenerator:
    def __init__(
        self,
        base_url: str,
        model: str,
        logprobs: bool = True,
        key_env: str = "BIPRISM_API_KEY",
        timeout: float = 120.0,
        post: Callable[[str, dict, dict, float], dict] = _post,
    ) -> None:
        parts = urlsplit(base_url)
        if parts.scheme != "https" and not (parts.scheme == "http" and parts.hostname in LOCAL):
            raise RunnerError("the endpoint must use https (http is allowed on localhost only)")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model, self.logprobs, self.timeout, self._post = model, logprobs, timeout, post
        self.headers = {"Content-Type": "application/json"}
        if os.environ.get(key_env):
            self.headers["Authorization"] = f"Bearer {os.environ[key_env]}"

    @property
    def capabilities(self) -> frozenset[str]:
        return frozenset({"generate", "logprobs"} if self.logprobs else {"generate"})

    def _call(self, prompt: str, **options: Any) -> dict:
        payload = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            **options,
        }
        reply = self._post(self.url, payload, self.headers, self.timeout)
        try:
            choice = reply["choices"][0]
            choice["message"]["content"]
        except (KeyError, IndexError, TypeError) as error:
            raise RunnerError("the endpoint reply has no answer text") from error
        return choice

    @staticmethod
    def _tokens(choice: dict) -> list[dict]:
        return (choice.get("logprobs") or {}).get("content") or []

    def greedy(self, prompts: list[str], max_new_tokens: int) -> list[dict[str, Any]]:
        rows = []
        for prompt in prompts:
            options: dict[str, Any] = {"temperature": 0, "max_tokens": max_new_tokens}
            if self.logprobs:
                options |= {"logprobs": True, "top_logprobs": 2}
            choice = self._call(prompt, **options)
            tokens = self._tokens(choice)
            features = None
            if self.logprobs and not tokens:
                raise RunnerError("the endpoint returned no logprobs; run with logprobs disabled")
            if tokens:
                chosen = [t["logprob"] for t in tokens]
                tops = [sorted((x["logprob"] for x in t["top_logprobs"]), reverse=True)
                        for t in tokens]  # fmt: skip
                margins = [t[0] - t[1] for t in tops if len(t) > 1]
                features = {
                    "n_answer_tokens": float(len(tokens)),
                    "mean_logprob": sum(chosen) / len(chosen),
                    "min_logprob": min(chosen),
                    "mean_margin": sum(margins) / len(margins) if margins else 0.0,
                    "first_token_logprob": chosen[0],
                }
            rows.append(
                {
                    "answer": (choice["message"]["content"] or "").strip(),
                    "features": features,
                    "state": None,
                    "n_prompt_tokens": None,
                    "ended": choice.get("finish_reason") == "stop",
                }
            )
        return rows

    def sample(self, prompt: str, k: int, seed: int, max_new_tokens: int, temperature, top_p):
        """``k`` separate calls: not every server supports ``n``."""
        options = {"temperature": temperature, "top_p": top_p, "max_tokens": max_new_tokens}
        return [
            (self._call(prompt, seed=seed + i, **options)["message"]["content"] or "").strip()
            for i in range(k)
        ]

    def p_true(self, prompts: list[str], yes: str, no: str) -> list[float]:
        """Log-odds from the top tokens of a one-token reply; a missing word gets the lowest one."""
        if not self.logprobs:
            raise RunnerError("P(True) needs an endpoint with logprobs")
        out = []
        for prompt in prompts:
            choice = self._call(prompt, temperature=0, max_tokens=1, logprobs=True, top_logprobs=20)
            tokens = self._tokens(choice)
            if not tokens or not tokens[0]["top_logprobs"]:
                raise RunnerError("the endpoint returned no logprobs")
            top = tokens[0]["top_logprobs"]
            floor = min(t["logprob"] for t in top)
            mass = {}
            for word in (yes, no):
                same = [
                    math.exp(t["logprob"])
                    for t in top
                    if t["token"].strip().lower() == word.lower()
                ]
                mass[word] = math.log(sum(same)) if same and sum(same) > 0 else floor
            out.append(mass[yes] - mass[no])
        return out
