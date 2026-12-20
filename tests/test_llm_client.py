import json
from types import SimpleNamespace

import pytest

import llm_client
from llm_client import (MAX_NUM_CTX, GenerationError, OllamaClient, OutputTooLong, _loop_reason,
                        context_size, estimate_tokens)


def test_small_prompt_keeps_configured_window():
    assert context_size("x" * 1000, base=16384, num_predict=8192) == 16384


def test_large_prompt_grows_window_in_steps():
    prompt = "x" * 30000
    size = context_size(prompt, base=16384, num_predict=8192)
    assert size >= estimate_tokens(prompt) + 8192
    assert size % llm_client.CTX_STEP == 0


def test_loop_detection():
    assert _loop_reason("normal text " + "".join(f"value {i}, " for i in range(200))) is None
    assert "repeating" in _loop_reason("start " + '{"a": 1}, ' * 100)
    assert _loop_reason("x" + " " * 400) == "endless whitespace"


class FakeOllama:
    """Replaces ollama.Client: streams a fixed answer, lists one model."""

    def __init__(self, content='{"ok": true}', digest="digest-1", done_reason="stop", prompt_tokens=100):
        self.content, self.digest, self.done_reason = content, digest, done_reason
        self.prompt_tokens = prompt_tokens
        self.requests = []

    def list(self):
        return SimpleNamespace(models=[SimpleNamespace(model="fake:1b", digest=self.digest)])

    def chat(self, stream=False, **kwargs):
        self.requests.append(kwargs)
        yield {"message": {"content": self.content}}
        yield {"message": {}, "done": True, "done_reason": self.done_reason,
               "prompt_eval_count": self.prompt_tokens, "eval_count": 5}


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(llm_client, "DEBUG_PATH", tmp_path / "debug")
    c = OllamaClient(model="fake:1b", cache_path=tmp_path / "cache")
    c._client = FakeOllama()
    return c


def test_answer_is_cached_with_token_counts(client):
    first = client.chat("prompt")
    second = client.chat("prompt")
    assert not first.cached and second.cached
    assert second.content == '{"ok": true}'
    assert second.prompt_tokens == 100 and second.model_digest == "digest-1"
    assert len(client._client.requests) == 1


def test_updated_model_is_not_answered_from_cache(client, tmp_path):
    client.chat("prompt")
    updated = OllamaClient(model="fake:1b", cache_path=tmp_path / "cache")
    updated._client = FakeOllama(content='{"ok": false}', digest="digest-2")
    response = updated.chat("prompt")
    assert not response.cached and response.content == '{"ok": false}'


def test_cache_entries_without_digest_are_still_used(client):
    key = client._cache_key("prompt", None, None, client.options_for("prompt"))
    client._cache_file(key).write_text(json.dumps({"content": "old", "model": "fake:1b"}))
    assert client.chat("prompt").content == "old"


def test_seed_override_changes_request_and_cache_key(client):
    client.chat("prompt")
    response = client.chat("prompt", seed=7)
    assert not response.cached
    assert client._client.requests[-1]["options"]["seed"] == 7


def test_window_is_sized_per_prompt(client):
    client.chat("x" * 60000)
    assert client._client.requests[-1]["options"]["num_ctx"] > client.options["num_ctx"]


def test_prompt_too_large_for_any_window(client):
    with pytest.raises(GenerationError, match="does not fit"):
        client.chat("x" * int(MAX_NUM_CTX * llm_client.CHARS_PER_TOKEN))


def test_answer_cut_off_at_token_limit(client):
    client._client = FakeOllama(done_reason="length")
    with pytest.raises(OutputTooLong):
        client.chat("prompt")


def test_full_context_window_is_an_error(client):
    client._client = FakeOllama(prompt_tokens=client.options["num_ctx"])
    with pytest.raises(GenerationError, match="context window full"):
        client.chat("prompt")
