"""A question that names a symbol gets the line that defines it, above the lines that use it."""
import pytest

from cogito_estella import Estella
from cogito_estella.mcp.definitions import asked_names, definition_lines


@pytest.mark.parametrize(("question", "names"), [
    ("AsyncClient", ["AsyncClient"]),
    ("response", ["response"]),
    ("Rack::Response", ["Response"]),
    ("How does RotatingFileHandler roll over?", ["RotatingFileHandler"]),
    ("where is max_retries read", ["max_retries"]),
    ("what does `retry` do", ["retry"]),
    ("how is the session closed", []),
])
def test_names_asked_for(question, names):
    assert asked_names(question) == names


@pytest.mark.parametrize(("name", "line"), [
    ("Client", "class Client(BaseClient):"),
    ("Mutex", "class ABSL_LOCKABLE ABSL_ATTRIBUTE_WARN_UNUSED Mutex {"),
    ("Run", "func (engine *Engine) Run(addr ...string) (err error) {"),
    ("Changeset", "defmodule Ecto.Changeset do"),
    ("Runtime", "pub struct Runtime {"),
    ("Response", "class Response"),
    ("json", "exports.json = function (options) {"),
    ("MAX", "#define MAX 10"),
])
def test_a_definition_in_many_languages(name, line):
    texts = [f"x = {name}", line, f"return {name}(1)"]
    assert definition_lines([name], texts, ["a.x"] * 3, lambda s: True) == [1]


def test_uses_are_not_definitions():
    texts = ["class Child extends Client {", "new Client()", "class ClientError:", "# class of Client"]
    assert definition_lines(["Client"], texts, ["a.js"] * 4, lambda s: True) == []


def test_tests_and_forward_declarations_come_last():
    texts = ["class Mutex;", "class Mutex {", "class Mutex {"]
    order = definition_lines(["Mutex"], texts, ["fwd.h", "tests/mutex.cc", "sync/mutex.h"],
                             lambda s: True)
    assert order == [2, 0, 1]


def test_the_definition_leads_the_reply(tmp_path):
    (tmp_path / "use.py").write_text("from client import Client\n" + "".join(f"r{i} = Client().get({i})\n"
                                                                        for i in range(200)))
    (tmp_path / "client.py").write_text("import os\n\n\nclass Client:\n    '''Sends requests.'''\n")
    reply = Estella(tmp_path).ask("Client")
    assert reply.startswith("From the indexed documents")      # not "Low confidence"
    assert reply.index("[client.py]") < reply.index("[use.py]")
    assert "  4: class Client:" in reply


def test_prose_is_left_alone(tmp_path):
    (tmp_path / "a.md").write_text("The class Client is old. " + "Filler words go here. " * 200)
    assert "class Client is old" in Estella(tmp_path).ask("Client")
