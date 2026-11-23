"""adapters.openai_chat against a local fake OpenAI-compatible endpoint (scripts/fake_openai_server.py)."""

import importlib
import logging
import time

import pytest
from fake_openai_server import FakeOpenAIServer

from energy_footprint.adapters.openai_chat import (
    DEFAULT_PROMPTS,
    ChatEndpoint,
    ChatError,
    ChatVariant,
    chat_url,
    guess_params_b,
    render_prompts,
)
from energy_footprint.core.estimate import PerUnitEnergy, estimate
from energy_footprint.core.measure import Variant, Workload

KEY = "test-key-not-real"
measure_module = importlib.import_module("energy_footprint.core.measure")


@pytest.fixture
def server():
    with FakeOpenAIServer(completion_tokens=20) as s:
        yield s


def endpoint(server, key=KEY, **kwargs) -> ChatEndpoint:
    return ChatEndpoint(server.url, key, "fake-llm-3b", **kwargs)


def test_chat_url_accepts_a_base_or_a_full_url():
    assert chat_url("http://ollama:11434/v1") == "http://ollama:11434/v1/chat/completions"
    assert chat_url("https://api.example.org/v1/ ") == "https://api.example.org/v1/chat/completions"
    assert chat_url("http://h/v1/chat/completions") == "http://h/v1/chat/completions"


def test_template_placeholders_are_filled_from_each_row():
    rows = [{"question": "Capital of Greece?", "id": 1}, {"question": "2 + 2?", "id": 2}]
    assert render_prompts("Q{{ id }}: {{question}}\nA:", rows) == ["Q1: Capital of Greece?\nA:", "Q2: 2 + 2?\nA:"]


def test_without_a_dataset_the_built_in_prompts_are_used():
    prompts = render_prompts("{{prompt}}")
    assert prompts == list(DEFAULT_PROMPTS) and len(prompts) == 20
    with pytest.raises(ValueError, match="no prompts dataset"):
        render_prompts("{{question}}")


def test_a_missing_column_names_the_columns_there_are():
    with pytest.raises(ValueError, match=r"no column 'question'.*Columns: text, id"):
        render_prompts("{{question}}", [{"text": "hi", "id": 1}])


@pytest.mark.parametrize(
    ("name", "size"),
    [
        ("llama3.2:3b", 3.0),
        ("Qwen2.5-0.5B-Instruct", 0.5),
        ("meta-llama/Llama-3.3-70B-Instruct", 70.0),
        ("phi3:3.8b", 3.8),
        ("gemma2:9b-instruct-q4_0", 9.0),
        ("mixtral-8x7b", None),
        ("gpt-4o-mini", None),
        ("model-7b-vs-13b", None),
    ],
)
def test_model_size_is_guessed_only_from_one_clear_size(name, size):
    assert guess_params_b(name) == size


def test_a_pass_sends_every_prompt_and_counts_output_tokens(server):
    workload = ChatVariant("fake", endpoint(server, max_tokens=50, temperature=0.0), ["a b c", "d e"]).build()
    assert isinstance(workload, Workload)
    workload.prepare()
    done = [workload.run(p) for p in workload.batches()]

    assert done == [20, 20]
    assert workload.totals() == {
        "requests": 2,
        "input_tokens": 5,
        "output_tokens": 40,
        "served_models": ["fake-llm-3b"],
    }
    assert workload.totals(skip=1)["input_tokens"] == 2
    request = server.received[0]
    assert request["path"] == "/v1/chat/completions"
    assert request["body"] == {
        "model": "fake-llm-3b",
        "messages": [{"role": "user", "content": "a b c"}],
        "max_tokens": 50,
        "temperature": 0.0,
        "stream": False,
    }


def test_request_unit_counts_one_per_request(server):
    workload = ChatVariant("fake", endpoint(server), ["x"], unit="request").build()
    workload.prepare()
    assert workload.run("x") == 1
    assert workload.last_reply.output_tokens == 20
    with pytest.raises(ValueError, match="Unit must be"):
        ChatVariant("fake", endpoint(server), ["x"], unit="word").build()


def test_the_key_goes_only_in_the_authorization_header(server, caplog):
    caplog.set_level(logging.DEBUG)
    ep = endpoint(server)
    workload = ChatVariant("fake", ep, ["hello"]).build()
    workload.prepare()
    workload.run("hello")

    headers = server.received[0]["headers"]
    assert headers["Authorization"] == f"Bearer {KEY}"
    assert KEY not in str(server.received[0]["body"])
    assert KEY not in repr(ep) and KEY not in str(workload.totals())
    assert all(KEY not in record.getMessage() for record in caplog.records)


def test_no_key_sends_no_authorization_header(server):
    endpoint(server, key=None).complete("hi")
    assert "Authorization" not in server.received[0]["headers"]


def test_a_reply_without_usage_is_a_clear_error(server):
    server.mode = "no-usage"
    with pytest.raises(ChatError, match="no token counts"):
        endpoint(server).complete("hi")


def test_server_errors_name_the_status_but_not_the_key(server):
    server.mode = "error"
    with pytest.raises(ChatError, match="HTTP 500") as e:
        endpoint(server).complete("hi")
    assert KEY not in str(e.value)


def test_a_slow_endpoint_times_out_instead_of_hanging(server):
    server.mode, server.delay_s = "slow", 2.0
    started = time.perf_counter()
    with pytest.raises(ChatError, match=r"No reply .* within 0.3 s"):
        endpoint(server, timeout_s=0.3).complete("hi")
    assert time.perf_counter() - started < 1.5


def test_an_unreachable_endpoint_is_a_clear_error():
    with pytest.raises(ChatError, match="failed: ConnectionError") as e:
        ChatEndpoint("http://127.0.0.1:9/v1", KEY, "m", timeout_s=2).complete("hi")
    assert KEY not in str(e.value)


def test_the_variant_runs_through_estimate_end_to_end(server):
    variant = ChatVariant("fake-llm-3b", endpoint(server), ["a", "b", "c"])
    assert isinstance(variant, Variant)
    workload = variant.build()
    m = estimate(
        workload,
        variant=variant.name,
        energy_wh=PerUnitEnergy(0.0002),
        intensity_g_per_kwh=100.0,
        basis={"method": "user-wh-per-unit"},
        warmup_runs=1,
        repetitions=1,
    )
    assert m.measurement_mode == "estimated-per-token"
    assert m.units == 60 and m.latency_count == 3
    assert m.energy_kwh == pytest.approx(60 * 0.0002 / 1000)
    # Warm-up replies are kept but can be skipped when totalling
    assert workload.totals(skip=3)["requests"] == 3 and len(workload.replies) == 6
