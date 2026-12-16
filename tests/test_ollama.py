"""Tests for the Ollama (Granite) provider, against a small local stand-in server."""

import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from legalrag.answering import write_answer
from legalrag.llm import LLM, OLLAMA_CONTEXT, ollama_models
from legalrag.types import Chunk

MODEL = "granite4.2:3b"


@pytest.fixture
def server(monkeypatch):
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def _reply(self, body, status=200):
            self.send_response(status)
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def do_GET(self):
            self._reply({"models": [{"name": MODEL}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            if body["model"] != MODEL:
                return self._reply({"error": f"model '{body['model']}' not found"}, 404)
            self._reply(
                {"message": {"content": "Notify the Regulator [1]."}, "prompt_eval_count": 50, "eval_count": 7}
            )

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    monkeypatch.setenv("OLLAMA_HOST", f"127.0.0.1:{httpd.server_port}")
    yield requests
    httpd.shutdown()
    httpd.server_close()


def test_granite_writes_a_cited_answer(server):
    llm = LLM(f"ollama:{MODEL}", max_tokens=300, cache_dir=None)
    context = [Chunk(chunk_id="1::a", doc_id="1", text="A firm must notify the Regulator.")]
    assert write_answer(llm, "Who must be told?", context) == ("Notify the Regulator [1].", [1], False)
    assert (llm.usage.input_tokens, llm.usage.output_tokens) == (50, 7)
    sent = server[0]
    assert [m["role"] for m in sent["messages"]] == ["system", "user"]
    assert "A firm must notify the Regulator." in sent["messages"][1]["content"]
    assert sent["options"]["num_ctx"] == OLLAMA_CONTEXT and sent["options"]["num_predict"] == 300
    assert sent["options"]["temperature"] == 0


def test_missing_model_gives_a_readable_error(server):
    with pytest.raises(RuntimeError, match="not found"):
        LLM("ollama:other", cache_dir=None).complete("s", "p")


def test_model_list(server):
    assert ollama_models() == [MODEL]


def test_model_list_is_empty_when_no_server(monkeypatch):
    monkeypatch.setenv("OLLAMA_HOST", "http://127.0.0.1:9")
    assert ollama_models() == []


@pytest.mark.parametrize(
    "spec, family",
    [("ollama:granite4.2:3b", "granite"), ("ollama:ibm/granite4.2:8b", "granite"), ("openai:gpt-x", "openai")],
)
def test_family_comes_from_the_model_not_the_server(spec, family):
    assert LLM(spec).family == family
