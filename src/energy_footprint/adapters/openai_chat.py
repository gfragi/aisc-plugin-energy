"""An LLM behind an OpenAI-compatible chat endpoint as a workload: one batch is one request.

`ChatVariant("llama3.2:3b", ChatEndpoint(url, key, "llama3.2:3b"), prompts)` sends every prompt once per
pass to `{url}/chat/completions` (non-streaming) and counts the output tokens the endpoint reports in
`usage`. With `unit="request"` each request counts as one unit instead.

Prompts come from a template with `{{column}}` placeholders filled from each dataset row, the format of
AISC's LLM Evaluation plugin, so one prompts dataset works in both. Without a dataset, `DEFAULT_PROMPTS`
(short, generic questions) are used.

The API key is sent only in the Authorization header: it is never logged, shown in errors or kept in
results.
"""

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

UNITS = ("token", "request")
DEFAULT_TEMPLATE = "{{prompt}}"
PLACEHOLDER = re.compile(r"\{\{\s*([^{}]+?)\s*\}\}")
# Error bodies are shown shortened, so a long HTML error page doesn't flood the report
MAX_ERROR_BODY = 200

DEFAULT_PROMPTS = (
    "Explain in two sentences why the sky is blue.",
    "Give three tips for writing clear emails.",
    "What is the difference between weather and climate?",
    "Summarise the water cycle for a ten-year-old.",
    "List five common uses of a spreadsheet.",
    "Write a haiku about autumn leaves.",
    "What does a database index do, briefly?",
    "Describe how a bicycle gear system works.",
    "Translate 'Good morning, how are you?' into French and Spanish.",
    "Why do we have leap years?",
    "Suggest a name for a small bakery and explain it in one sentence.",
    "What are the main parts of a plant cell?",
    "Explain what an API is to someone who does not program.",
    "Give a short recipe for a simple tomato sauce.",
    "What is renewable energy? Give two examples.",
    "Write one sentence that uses the word 'serendipity'.",
    "How does a refrigerator keep food cold?",
    "What is the Pythagorean theorem?",
    "Name three ways to save electricity at home.",
    "Explain the difference between a virus and a bacterium in two sentences.",
)


class ChatError(RuntimeError):
    """A request to the chat endpoint failed or its reply can't be used."""


def chat_url(base_url: str) -> str:
    """The chat completions URL from a base URL such as https://api.openai.com/v1 or http://ollama:11434/v1."""
    url = base_url.strip().rstrip("/")
    return url if url.endswith("/chat/completions") else f"{url}/chat/completions"


def render_prompts(template: str, rows: Iterable[Mapping[str, Any]] | None = None) -> list[str]:
    """Fill `{{column}}` placeholders from each row; without rows, the built-in prompts fill `{{prompt}}`."""
    if rows is None:
        if set(PLACEHOLDER.findall(template)) - {"prompt"}:
            raise ValueError("The prompt template uses columns other than {{prompt}}, but no prompts dataset was given")
        rows = [{"prompt": p} for p in DEFAULT_PROMPTS]
    prompts = []
    for row in rows:

        def fill(match: re.Match, row: Mapping[str, Any] = row) -> str:
            column = match.group(1)
            if column not in row:
                raise ValueError(
                    f"The prompt template uses '{{{{{column}}}}}', but the dataset has no column '{column}'. "
                    f"Columns: {', '.join(map(str, row))}"
                )
            value = row[column]
            return "" if value is None else str(value)

        prompts.append(PLACEHOLDER.sub(fill, template))
    return prompts


def guess_params_b(model_name: str) -> float | None:
    """Parameters in billions from a model name with one size part: 'llama3.2:3b' -> 3, 'Qwen2.5-0.5B' -> 0.5.

    Returns None when there is no size or more than one ('mixtral-8x7b' is a mixture of experts and isn't
    guessed), so the caller asks for the size instead of guessing wrong.
    """
    sizes = re.findall(r"(?<![\w.])(\d+(?:\.\d+)?)[bB](?![a-zA-Z0-9])", model_name.replace("_", "-"))
    if len(sizes) != 1 or re.search(r"\d+x\d+(\.\d+)?[bB]", model_name):
        return None
    return float(sizes[0])


@dataclass(frozen=True, slots=True)
class ChatReply:
    output_tokens: int
    input_tokens: int
    model: str | None


@dataclass(frozen=True)
class ChatEndpoint:
    """Where and how to send the requests. The key is excluded from repr, so it never reaches a log."""

    url: str
    api_key: str | None = field(repr=False)
    model: str
    timeout_s: float = 120.0
    max_tokens: int = 256
    temperature: float = 0.0

    def complete(self, prompt: str, session: Any = None) -> ChatReply:
        import requests

        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = {
            "model": self.model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "stream": False,
        }
        url = chat_url(self.url)
        post = session.post if session is not None else requests.post
        try:
            response = post(url, json=body, headers=headers, timeout=self.timeout_s)
        except requests.Timeout as e:
            raise ChatError(f"No reply from {url} within {self.timeout_s:g} s") from e
        except requests.RequestException as e:
            # The exception names the URL and the failure, not the headers
            raise ChatError(f"Request to {url} failed: {type(e).__name__}: {e}") from e
        if not response.ok:
            raise ChatError(f"HTTP {response.status_code} from {url}: {response.text[:MAX_ERROR_BODY]}")
        try:
            data = response.json()
        except ValueError as e:
            raise ChatError(f"The reply from {url} is not JSON") from e
        usage = data.get("usage") if isinstance(data, dict) else None
        if not isinstance(usage, dict) or usage.get("completion_tokens") is None:
            raise ChatError(
                f"The reply from {url} has no token counts ('usage.completion_tokens'), so tokens can't be "
                "counted. Use an endpoint that reports usage (OpenAI, vLLM, Ollama and llama.cpp do)."
            )
        return ChatReply(
            output_tokens=int(usage["completion_tokens"]),
            input_tokens=int(usage.get("prompt_tokens") or 0),
            model=data.get("model"),
        )


class ChatWorkload:
    """Sends each prompt as one request; a request completes its output tokens (or 1 request).

    `replies` keeps every reply in order, warm-up ones included, so a caller can total the input tokens of
    the measured requests; `last_reply` is the latest one, e.g. for a per-request energy estimate.
    `on_request(replies so far)` is called after each request, e.g. for progress.
    """

    def __init__(self, endpoint: ChatEndpoint, prompts: list[str], unit: str = "token"):
        if unit not in UNITS:
            raise ValueError(f"Unit must be one of {', '.join(UNITS)}, not '{unit}'")
        self.endpoint = endpoint
        self.prompts = prompts
        self.unit = unit
        self.replies: list[ChatReply] = []
        self.on_request: Callable[[int], None] | None = None
        self._session = None

    @property
    def last_reply(self) -> ChatReply | None:
        return self.replies[-1] if self.replies else None

    def prepare(self) -> None:
        import requests

        # One connection for all requests, so connection setup isn't part of each latency; kept when prepared
        # again, so requests sent before measuring (warm-up) open the connection the measured ones reuse
        if self._session is None:
            self._session = requests.Session()

    def batches(self) -> list[str]:
        return self.prompts

    def run(self, prompt: str) -> int:
        reply = self.endpoint.complete(prompt, self._session)
        self.replies.append(reply)
        if self.on_request is not None:
            self.on_request(len(self.replies))
        return reply.output_tokens if self.unit == "token" else 1

    def totals(self, skip: int = 0) -> dict[str, Any]:
        """Requests, input and output tokens and the served model names, after the first `skip` replies."""
        replies = self.replies[skip:]
        return {
            "requests": len(replies),
            "input_tokens": sum(r.input_tokens for r in replies),
            "output_tokens": sum(r.output_tokens for r in replies),
            "served_models": sorted({r.model for r in replies if r.model}),
        }


class ChatVariant:
    """One model behind an endpoint, with the prompts to send."""

    def __init__(self, name: str, endpoint: ChatEndpoint, prompts: list[str], unit: str = "token"):
        self.name = name
        self.endpoint = endpoint
        self.prompts = prompts
        self.unit = unit

    def build(self) -> ChatWorkload:
        if not self.prompts:
            raise ValueError(f"Variant '{self.name}' has no prompts to send")
        return ChatWorkload(self.endpoint, list(self.prompts), self.unit)
