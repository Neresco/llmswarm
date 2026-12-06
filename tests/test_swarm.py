#!/usr/bin/env python3
"""Basic tests for LLMSwarm core functionality."""
import io
import json
import os
import sqlite3
import sys
import tempfile
import threading
import time
import urllib.error
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))

# Import the package (implementation now lives in the llmswarm/ package).
# `client` holds the mutable per-member metrics state the tests assert on.
import llmswarm as swarm
from llmswarm import agent as agent_mod
from llmswarm import cli as cli_mod
from llmswarm import client
from llmswarm import horde as horde_mod
from llmswarm import server as server_mod


def test_msg_text():
    """Test msg_text helper with various content formats."""
    # String content
    assert swarm.msg_text({"content": "hello"}) == "hello"
    
    # List content (pi format)
    content = [{"type": "text", "text": "hello"}, {"type": "text", "text": "world"}]
    assert swarm.msg_text({"content": content}) == "hello world"
    
    # Missing content
    assert swarm.msg_text({}) == ""
    
    # Mixed content
    content = [{"type": "text", "text": "a"}, "b", {"type": "other"}]
    assert swarm.msg_text({"content": content}) == "a b"
    
    print("✓ test_msg_text passed")


def test_blackboard():
    """Test Blackboard class with temp database."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        bb = swarm.Blackboard(db_path, {"retention_days": 0})
        
        # Put and recall
        bb.put("test", "member1", "query", "hello world")
        bb.put("test", "member2", "query", "foo bar baz")
        
        # Test recall with BM25
        results = bb.recall("hello", limit=3)
        assert len(results) > 0
        assert any("member1" in r for r in results)
        
        # Test tail
        tail = bb.tail(n=5)
        assert len(tail) == 2
        
        # Test prune (no retention)
        pruned = bb.prune()
        assert pruned == 0
        
        print("✓ test_blackboard passed")


def test_blackboard_prune():
    """Test Blackboard pruning with retention."""
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = os.path.join(tmpdir, "test.db")
        bb = swarm.Blackboard(db_path, {"retention_days": 1})
        
        # Add old entry (manipulate timestamp)
        bb.put("old", "member", "query", "old content")
        
        # Manipulate timestamp to be 2 days old
        bb.db.execute("UPDATE entries SET ts = ? WHERE id = 1", 
                      (time.time() - 2 * 86400,))
        bb.db.commit()
        
        # Prune should remove it
        pruned = bb.prune()
        assert pruned == 1
        
        print("✓ test_blackboard_prune passed")


def test_blackboard_per_job_flush():
    """Horde flow: per-job tag write + flush, isolated from other jobs and boards."""
    with tempfile.TemporaryDirectory() as tmpdir:
        horde_db = os.path.join(tmpdir, "horde.db")
        main_db = os.path.join(tmpdir, "main.db")
        bbh = swarm.Blackboard(horde_db, {"retention_days": 0})
        bbm = swarm.Blackboard(main_db, {"retention_days": 0})

        tag_a, tag_b = "horde:111", "horde:222"
        # job A and job B interleave; main board gets a serve entry
        bbh.put("answer", "m1", tag_a, "answer A")
        bbh.put("answer", "m2", tag_b, "answer B")
        bbh.put("final", "judge", tag_a, "final A")
        bbm.put("answer", "m1", "chat", "serve entry")

        # flush only job A; job B and the main board survive
        assert bbh.delete_by_problem(tag_a) == 2
        rows = bbh.db.execute("SELECT problem FROM entries").fetchall()
        assert rows == [(tag_b,)]
        assert bbm.db.execute("SELECT count(*) FROM entries").fetchone()[0] == 1

        # second flush is idempotent
        assert bbh.delete_by_problem(tag_a) == 0

        print("\u2713 test_blackboard_per_job_flush passed")


def test_validate_config():
    """Test config validation."""
    # Valid config
    cfg = {
        "member": [
            {"name": "test1", "port": 8081, "roles": ["any"]},
            {"name": "test2", "port": 8082, "roles": ["worker"]},
        ],
        "serve": {"mode": "ensemble", "judge": "test1"},
        "blackboard": {"retention_days": 0},
    }
    issues = swarm.validate_config(cfg)
    errors = [i for i in issues if i.startswith("ERROR")]
    assert len(errors) == 0, f"Unexpected errors: {errors}"
    
    # Invalid config (duplicate name)
    cfg = {
        "member": [
            {"name": "test", "port": 8081},
            {"name": "test", "port": 8082},
        ],
        "serve": {},
    }
    issues = swarm.validate_config(cfg)
    assert any("Duplicate" in i for i in issues)
    
    # Invalid config (unknown judge)
    cfg = {
        "member": [{"name": "test", "port": 8081}],
        "serve": {"judge": "unknown"},
    }
    issues = swarm.validate_config(cfg)
    assert any("Judge" in i for i in issues)
    
    print("✓ test_validate_config passed")


def test_parse_subtasks():
    """Test subtask JSON parsing."""
    # Valid JSON
    text = '{"subtasks": [{"title": "a", "task": "do a"}, {"title": "b", "task": "do b"}]}'
    tasks = swarm.parse_subtasks(text)
    assert len(tasks) == 2
    assert tasks[0]["task"] == "do a"
    
    # Invalid JSON
    text = "not json at all"
    tasks = swarm.parse_subtasks(text)
    assert len(tasks) == 1  # Falls back to trivial subtask
    assert tasks[0]["task"] == "answer the question directly"
    
    print("✓ test_parse_subtasks passed")


def test_completion_messages():
    """Test text-completion prompt conversion to chat messages."""
    # Plain string prompt
    msgs = swarm.completion_messages({"prompt": "hello"})
    assert msgs == [{"role": "user", "content": "hello"}]

    # With system field
    msgs = swarm.completion_messages({"prompt": "hello", "system": "be terse"})
    assert msgs[0] == {"role": "system", "content": "be terse"}
    assert msgs[1] == {"role": "user", "content": "hello"}

    # List of strings
    msgs = swarm.completion_messages({"prompt": ["line1", "line2"]})
    assert msgs[-1]["content"] == "line1\nline2"

    # List with token-id arrays
    msgs = swarm.completion_messages({"prompt": [[1, 2, 3], "text"]})
    assert msgs[-1]["content"] == "1 2 3\ntext"

    # Numeric prompt
    msgs = swarm.completion_messages({"prompt": 42})
    assert msgs[-1]["content"] == "42"

    # Empty prompt
    msgs = swarm.completion_messages({})
    assert msgs[-1]["content"] == ""

    print("\u2713 test_completion_messages passed")


def test_reasoning_fields():
    """Test reasoning wire-format selection per member style."""
    class M:
        def __init__(self, reasoning="auto", reasoning_style="chat_template_kwargs"):
            self.reasoning = reasoning
            self.reasoning_style = reasoning_style

    # serve default off, member auto -> disabled via chat_template_kwargs
    swarm.set_serve_reasoning("off")
    swarm.set_request_reasoning(None)
    assert swarm.reasoning_fields(M()) == {"chat_template_kwargs": {"enable_thinking": False}}

    # member forced on overrides serve default
    assert swarm.reasoning_fields(M(reasoning="on")) == \
        {"chat_template_kwargs": {"enable_thinking": True}}

    # request override beats member and serve
    swarm.set_request_reasoning("on")
    assert swarm.reasoning_fields(M(reasoning="off")) == \
        {"chat_template_kwargs": {"enable_thinking": True}}

    # other wire styles
    swarm.set_request_reasoning(None)
    swarm.set_serve_reasoning("on")
    assert swarm.reasoning_fields(M(reasoning_style="enable_thinking")) == \
        {"enable_thinking": True}
    assert swarm.reasoning_fields(M(reasoning_style="thinking_type")) == \
        {"thinking": {"type": "enabled"}}
    swarm.set_serve_reasoning("off")
    assert swarm.reasoning_fields(M(reasoning_style="thinking_type")) == \
        {"thinking": {"type": "disabled"}}
    assert swarm.reasoning_fields(M(reasoning_style="reasoning_effort")) == \
        {"reasoning_effort": "none"}
    assert swarm.reasoning_fields(M(reasoning_style="none")) == {}

    print("\u2713 test_reasoning_fields passed")


def test_validate_config_agent_mode():
    """Agent mode must be accepted by config validation."""
    cfg = {
        "member": [{"name": "test", "port": 8081}],
        "serve": {"mode": "agent"},
    }
    issues = swarm.validate_config(cfg)
    errors = [i for i in issues if i.startswith("ERROR")]
    assert len(errors) == 0, f"Unexpected errors: {errors}"

    # Bogus mode must be rejected
    cfg = {"member": [{"name": "test", "port": 8081}], "serve": {"mode": "bogus"}}
    issues = swarm.validate_config(cfg)
    assert any("Invalid serve mode" in i for i in issues)

    print("\u2713 test_validate_config_agent_mode passed")


def test_metrics_tracking():
    """Member latency/health state is owned by the active Fleet."""
    class F:
        def __init__(self):
            self.metrics_lock = threading.Lock()
            self.member_latencies = {}
            self.health_cache = {}
    fleet = F()
    previous = client.get_current_fleet()
    client.set_current_fleet(fleet)
    try:
        swarm.log_member_call("test", 1.5, True)
        swarm.log_member_call("test", 2.5, False)
        assert len(fleet.member_latencies["test"]) == 2
        assert fleet.health_cache["test"][1] is False
    finally:
        client.set_current_fleet(previous)
    
    print("✓ test_metrics_tracking passed")


class _FakeResp:
    def __init__(self, data):
        self._b = json.dumps(data).encode()
    def __enter__(self):
        return self
    def __exit__(self, *a):
        return False
    def read(self):
        return self._b


def _req_header(req, name):
    return {k.lower(): v for k, v in req.header_items()}.get(name.lower())


def test_member_horde_fields():
    """Horde members carry horde_type/horde_model, are not launched, no base."""
    m = swarm.Member({"name": "h1", "horde_type": "text", "horde_model": "Llama-3.1-8B"}, "/bin/true")
    assert m.is_horde() is True
    assert m.is_external() is False
    assert m.horde_type == "text"
    assert m.horde_model == "Llama-3.1-8B"
    assert m.base == ""  # horde-routed: no direct base
    # invalid horde_type coerced to ""
    m2 = swarm.Member({"name": "h2", "horde_type": "bogus", "horde_model": "X"}, "/bin/true")
    assert m2.horde_type == ""
    # non-str horde_model coerced to ""
    m3 = swarm.Member({"name": "h3", "horde_model": 123}, "/bin/true")
    assert m3.horde_model == ""
    assert m3.is_horde() is False
    print("\u2713 test_member_horde_fields passed")


def test_config_horde_roundtrip():
    """norm_members / serialize_toml / validate carry horde fields."""
    rows = [{"name": "h1", "horde_type": "text", "horde_model": "Llama-3.1-8B", "enabled": True}]
    normed = swarm.norm_members(rows)
    assert normed[0]["horde_type"] == "text"
    assert normed[0]["horde_model"] == "Llama-3.1-8B"
    cfg = {"llama": {}, "serve": {}, "member": normed,
           "horde": {"context_fit": "grow", "nsfw": False,
                     "require_upfront_kudos": True, "quiet": False}}
    toml = swarm.serialize_toml(cfg, normed)
    assert 'horde_type = "text"' in toml
    assert 'horde_model = "Llama-3.1-8B"' in toml
    assert 'context_fit = "grow"' in toml
    assert "nsfw = false" in toml
    assert "require_upfront_kudos = true" in toml
    fd, path = tempfile.mkstemp(suffix=".toml")
    os.close(fd)
    try:
        open(path, "w").write(toml)
        loaded, _, _ = swarm.load_config(path)
        assert loaded["horde"]["context_fit"] == "grow"
        assert loaded["horde"]["nsfw"] is False
        assert loaded["horde"]["require_upfront_kudos"] is True
        assert loaded["horde"]["quiet"] is False
    finally:
        os.unlink(path)
    issues = swarm.validate_config({"member": [{"name": "x", "horde_type": "bogus"}], "serve": {}})
    assert any("horde_type" in i for i in issues)
    issues = swarm.validate_config({"member": rows, "serve": {},
                                    "horde": {"context_fit": "bogus"}})
    assert any("context_fit" in i for i in issues)
    print("\u2713 test_config_horde_roundtrip passed")


def test_save_horde_member_roundtrip():
    """Saving a config with a horde member serializes and reloads it intact."""
    import tempfile, os
    members = [
        {"name": "ext", "url": "http://1.2.3.4:5002", "role": "worker",
         "enabled": True, "reasoning": "auto", "reasoning_style": "chat_template_kwargs",
         "system_prompt": "", "system_prompt_enabled": False,
         "horde_type": "", "horde_model": ""},
        {"name": "horde", "url": "", "role": "worker",
         "enabled": True, "reasoning": "auto", "reasoning_style": "chat_template_kwargs",
         "system_prompt": "", "system_prompt_enabled": False,
         "horde_type": "text", "horde_model": "Swarm_Test/X"},
    ]
    cfg = {"llama": {"server_bin": "/bin/true"}, "serve": {"host": "127.0.0.1",
           "port": 5100, "mode": "ensemble", "reasoning": "off"},
           "member": members}
    toml_text = swarm.serialize_toml(cfg, members)
    fd, path = tempfile.mkstemp(suffix=".toml"); os.close(fd)
    try:
        open(path, "w").write(toml_text)
        _, members2, _ = swarm.load_config(path)
        assert members2["horde"].is_horde() is True
        assert members2["horde"].horde_model == "Swarm_Test/X"
        assert members2["horde"].url == ""
        assert members2["ext"].is_external() is True
    finally:
        os.unlink(path)
    print("\u2713 test_save_horde_member_roundtrip passed")


def test_messages_to_prompt():
    """chat messages serialize into the flat horde prompt."""
    msgs = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "hi"}]
    p = client._messages_to_prompt(msgs)
    assert "SYSTEM: be brief" in p
    assert "USER: hi" in p
    # multi-part content flattened to text
    p2 = client._messages_to_prompt([{"role": "user", "content": [
        {"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}])
    assert "a b" in p2
    print("\u2713 test_messages_to_prompt passed")


def test_horde_text_generate():
    """horde submit + poll loop sends the current request contract."""
    calls = {"n": 0, "requests": []}
    def fake_urlopen(req, timeout=30):
        calls["requests"].append(req)
        url = req.full_url
        if url.endswith("/async"):
            return _FakeResp({"id": "job1", "kudos": 3.0})
        if "/status/job1" in url:
            calls["n"] += 1
            if calls["n"] < 3:  # first two polls: still queued
                return _FakeResp({"generations": []})
            return _FakeResp({"generations": [{"text": "hello from horde"}]})
        raise AssertionError("unexpected url " + url)
    orig = client.urllib.request.urlopen
    client.urllib.request.urlopen = fake_urlopen
    try:
        out = client.horde_text_generate("http://cluster", "key", "Llama-3.1-8B",
                                         "prompt here", max_length=100,
                                         timeout=5, poll_interval=0.01,
                                         max_context_length=4096,
                                         context_fit="grow")
        assert out == "hello from horde"
        assert calls["n"] == 3
    finally:
        client.urllib.request.urlopen = orig
    async_body = json.loads(calls["requests"][0].data.decode())
    assert async_body["context_fit"] == "grow"
    assert async_body["params"]["max_context_length"] == 4096
    assert len(client.CLIENT_AGENT.split(":", 2)) == 3
    for req in calls["requests"]:
        assert _req_header(req, "Client-Agent") == client.CLIENT_AGENT
    assert all(r.get_method() != "DELETE" for r in calls["requests"])
    print("\u2713 test_horde_text_generate passed")


def test_horde_text_generate_cancel_on_timeout():
    """A polling timeout cancels the job so the master can release it."""
    requests = []
    def fake_urlopen(req, timeout=30):
        requests.append(req)
        if req.full_url.endswith("/async"):
            return _FakeResp({"id": "job-timeout"})
        if "/status/job-timeout" in req.full_url:
            return _FakeResp({"generations": []})
        raise AssertionError("unexpected url " + req.full_url)
    orig = client.urllib.request.urlopen
    client.urllib.request.urlopen = fake_urlopen
    try:
        try:
            client.horde_text_generate("http://cluster", "key", "M", "p",
                                       timeout=0.01, poll_interval=0.001)
        except TimeoutError:
            pass
        else:
            raise AssertionError("expected TimeoutError")
    finally:
        client.urllib.request.urlopen = orig
    assert any(r.get_method() == "DELETE" and
               r.full_url.endswith("/status/job-timeout") for r in requests)
    print("\u2713 test_horde_text_generate_cancel_on_timeout passed")


def test_horde_pop_contract():
    """The worker declares a validated, prompt-only, multi-thread bridge."""
    from llmswarm import horde as horde_mod
    body = horde_mod._pop_body("worker", "Swarm_Test/m1", "named", 512,
                               4096, 4,
                               {"nsfw": False, "require_upfront_kudos": True})
    assert body["name"] == "worker"
    assert body["models"] == ["Swarm_Test/m1"]
    assert body["max_context_length"] == 4096
    assert body["bridge_agent"] == client.BRIDGE_AGENT
    assert body["threads"] == 4
    assert body["priority_usernames"] == []
    assert body["nsfw"] is False
    assert body["require_upfront_kudos"] is True
    assert body["prompt_jobs"] is True
    assert body["chat_jobs"] is False
    print("\u2713 test_horde_pop_contract passed")


def test_raw_complete_forwards_genkey():
    """Horde-origin generations are marked as background work for koboldcpp."""
    class M:
        name = "m1"
        base = "http://m1"
        temperature = None
        system_prompt = ""
        system_prompt_enabled = False
        def is_horde(self):
            return False
    class F:
        members = {"m1": M()}
    captured = {}
    def fake_urlopen(req, timeout=None):
        captured["body"] = json.loads(req.data.decode())
        return _FakeResp({"choices": [{"text": "ok"}]})
    orig = client.urllib.request.urlopen
    client.urllib.request.urlopen = fake_urlopen
    try:
        out = client.raw_complete(F(), "m1", "p", max_length=10,
                                  params={"genkey": "HORDEREQ_job1"})
        assert out == "ok"
    finally:
        client.urllib.request.urlopen = orig
    assert captured["body"]["genkey"] == "HORDEREQ_job1"
    print("\u2713 test_raw_complete_forwards_genkey passed")


def test_chat_routes_horde_member():
    """chat() routes horde members through _horde_call, not direct HTTP."""
    class M:
        def __init__(self):
            self.name = "h1"; self.horde_model = "Llama-3.1-8B"; self.horde_type = "text"
            self.temperature = 0.7; self.system_prompt = ""; self.system_prompt_enabled = False
            self.url = ""; self.host = ""
        def is_horde(self):
            return True
        def is_external(self):
            return False
    class F:
        def __init__(self):
            self.members = {"h1": M()}
            self.cfg = {"horde": {"cluster": "http://c", "api_key": "k"}}
    got = {}
    def fake_horde_call(fleet, name, m, prompt, max_length, temperature, min_p, timeout):
        got["prompt"] = prompt
        return "ROUTED"
    orig = client._horde_call
    client._horde_call = fake_horde_call
    try:
        out = client.chat(F(), "h1", [{"role": "user", "content": "hello"}])
        assert out == "ROUTED"
        assert got["prompt"] == "USER: hello"
    finally:
        client._horde_call = orig
    print("\u2713 test_chat_routes_horde_member passed")


def test_save_boot_fields_preserved():
    """UI normalization must not erase launch-only member settings."""
    rows = [{"name": "local", "model": "models/m.gguf", "port": 8081,
             "ctx": 16384, "device": "VULKAN0", "enabled": True}]
    normed = swarm.norm_members(rows)
    merged = server_mod._with_boot_fields(normed, rows)
    assert merged[0]["model"] == "models/m.gguf"
    assert merged[0]["ctx"] == 16384
    assert server_mod._restart_key(rows) == server_mod._restart_key(merged)
    toml = swarm.serialize_toml({"llama": {}, "serve": {}, "member": rows}, merged)
    assert 'model = "models/m.gguf"' in toml
    assert "port = 8081" in toml
    assert "ctx = 16384" in toml
    assert 'device = "VULKAN0"' in toml
    assert server_mod.HERE.exists()  # dump_requests path resolves
    print("\u2713 test_save_boot_fields_preserved passed")


def test_chat_preserves_http_error_for_horde_retry():
    """chat() keeps HTTPError (and body) so the judge 503 ladder can retry."""
    class M:
        name = "m1"
        base = "http://m1"
        temperature = None
        system_prompt = ""
        system_prompt_enabled = False
        reasoning = "off"
        reasoning_style = "none"
        def is_horde(self):
            return False
    class F:
        members = {"m1": M()}
    def fake_urlopen(req, timeout=None):
        raise urllib.error.HTTPError(
            req.full_url, 503, "Service Unavailable", {},
            io.BytesIO(b"sending requests too quickly, try again in 5 seconds"))
    orig = client.urllib.request.urlopen
    client.urllib.request.urlopen = fake_urlopen
    try:
        try:
            client.chat(F(), "m1", [{"role": "user", "content": "hi"}])
        except urllib.error.HTTPError as e:
            assert e.code == 503
            assert "try again in 5" in e.detail
        else:
            raise AssertionError("expected HTTPError")
    finally:
        client.urllib.request.urlopen = orig
    print("\u2713 test_chat_preserves_http_error_for_horde_retry passed")


def test_cli_agent_mode_assigns_judge():
    """Agent mode resolves a judge instead of using an unbound local."""
    class M:
        def __init__(self, role="worker"):
            self.enabled = True
            self.role = role
    members = {"a": M(), "b": M("judge")}
    captured = {}
    orig = (sys.argv, cli_mod.load_config, cli_mod.Fleet, cli_mod.Blackboard,
            cli_mod.run_agent_swarm)
    try:
        sys.argv = ["swarm.py", "ask", "--mode", "agent",
                    "--problem", "p", "--config", "x"]
        cli_mod.load_config = lambda path: (
            {"llama": {}, "serve": {}}, members, ["a", "b"])
        cli_mod.Fleet = lambda cfg, mem, order: object()
        cli_mod.Blackboard = lambda *a, **k: object()
        def fake_run(fleet, bb, problem, active, judge, tools=None):
            captured["judge"] = judge
            captured["active"] = active
            return "ok", {}, {}
        cli_mod.run_agent_swarm = fake_run
        cli_mod.main()
        assert captured["judge"] == "b"
        assert captured["active"] == ["a", "b"]
    finally:
        (sys.argv, cli_mod.load_config, cli_mod.Fleet, cli_mod.Blackboard,
         cli_mod.run_agent_swarm) = orig
    print("\u2713 test_cli_agent_mode_assigns_judge passed")


def test_public_config_redacts_secrets():
    """/api/config view hides keys but keeps presence flags and other values."""
    class F:
        order = []
    cfg = {"serve": {"api_token": "tok", "mode": "ensemble"},
           "horde": {"api_key": "key", "cluster": "http://c"}}
    pub = server_mod._public_config(cfg, F())
    assert pub["serve"]["api_token"] == "***"
    assert pub["serve"]["has_api_token"] is True
    assert pub["horde"]["api_key"] == "***"
    assert pub["horde"]["has_api_key"] is True
    assert pub["horde"]["cluster"] == "http://c"
    assert cfg["horde"]["api_key"] == "key"
    print("\u2713 test_public_config_redacts_secrets passed")


def test_remote_api_requires_token():
    """Loopback is trusted; remote /v1/* needs a matching bearer token."""
    open_cfg = {"serve": {}}
    token_cfg = {"serve": {"api_token": "secret"}}
    assert server_mod._remote_authorized("127.0.0.1", {}, open_cfg) is True
    assert server_mod._remote_authorized("192.168.1.20", {}, open_cfg) is False
    assert server_mod._remote_authorized(
        "192.168.1.20", {"Authorization": "Bearer secret"}, token_cfg) is True
    assert server_mod._remote_authorized(
        "192.168.1.20", {"X-API-Key": "secret"}, token_cfg) is True
    assert server_mod._remote_authorized(
        "192.168.1.20", {"Authorization": "Bearer wrong"}, token_cfg) is False
    print("\u2713 test_remote_api_requires_token passed")


def test_execute_tool_scoped():
    """Agent tools are opt-in, shell-free, and confined to their root."""
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = agent_mod.execute_tool(
            "write", {"path": "notes/a.txt", "content": "hello"},
            root=root, allowed={"write", "read"})
        assert "Written" in out
        assert agent_mod.execute_tool(
            "read", {"path": "notes/a.txt"},
            root=root, allowed={"read"}) == "hello"
        blocked = agent_mod.execute_tool(
            "read", {"path": "../outside"}, root=root, allowed={"read"})
        assert "outside agent tool root" in blocked
        denied = agent_mod.execute_tool(
            "bash", {"command": "echo hi"}, root=root, allowed={"read"})
        assert "not allowed" in denied
        ok = agent_mod.execute_tool(
            "bash", {"command": "printf hi"}, root=root, allowed={"bash"})
        assert ok.strip() == "hi"
    print("\u2713 test_execute_tool_scoped passed")


def test_show_details_uses_text_content():
    """Model output in showDetails is inserted as text, never HTML."""
    src = (HERE / "llmswarm" / "ui.py").read_text()
    start = src.index("function showDetails(){")
    segment = src[start:start + 2200]
    assert "innerHTML" not in segment
    assert "textContent" in segment
    assert "replaceChildren" in segment
    print("\u2713 test_show_details_uses_text_content passed")


def test_deadline_helpers_clamp_to_remaining():
    """Deadline helpers never sleep or wait past the remaining budget."""
    deadline = time.monotonic() + 0.01
    assert 0.0 <= horde_mod._remaining(deadline) <= 0.02
    slept = []
    orig_sleep = horde_mod.time.sleep
    horde_mod.time.sleep = lambda seconds: slept.append(seconds)
    try:
        horde_mod._bounded_sleep(deadline, 5)
    finally:
        horde_mod.time.sleep = orig_sleep
    assert slept and slept[0] <= 0.02
    assert horde_mod._bounded_timeout(deadline, 30) == 1
    print("\u2713 test_deadline_helpers_clamp_to_remaining passed")


def test_horde_stats_exposes_counters():
    """Operational counters are part of /api/horde_stats from startup."""
    stats = horde_mod.new_horde_stats(123.0)
    for key in horde_mod.STAT_COUNTERS:
        assert stats[key] == 0
    assert stats["started"] == 123.0
    assert stats["last_fault"] is None
    print("\u2713 test_horde_stats_exposes_counters passed")


def test_horde_text_generate_cancel_on_fault():
    """A faulted job is cancelled too, not only a timed-out one."""
    requests = []
    def fake_urlopen(req, timeout=30):
        requests.append(req)
        if req.full_url.endswith("/async"):
            return _FakeResp({"id": "job-fault"})
        if "/status/job-fault" in req.full_url:
            return _FakeResp({"faulted": True})
        raise AssertionError("unexpected url " + req.full_url)
    orig = client.urllib.request.urlopen
    client.urllib.request.urlopen = fake_urlopen
    try:
        try:
            client.horde_text_generate("http://cluster", "key", "M", "p",
                                       timeout=1, poll_interval=0.001)
        except RuntimeError as e:
            assert "faulted" in str(e)
        else:
            raise AssertionError("expected RuntimeError")
    finally:
        client.urllib.request.urlopen = orig
    assert any(r.get_method() == "DELETE" and
               r.full_url.endswith("/status/job-fault") for r in requests)
    print("\u2713 test_horde_text_generate_cancel_on_fault passed")


def test_validate_config_singular_role_and_alt_judge():
    """Runtime role and horde alt_judge are validated against real fields."""
    issues = swarm.validate_config({"member": [{"name": "a", "role": "bogus"}],
                                    "serve": {}})
    assert any("role" in i for i in issues)
    issues = swarm.validate_config({"member": [{"name": "a"}], "serve": {},
                                    "horde": {"alt_judge": "missing"}})
    assert any(i.startswith("ERROR") and "alt_judge" in i for i in issues)
    issues = swarm.validate_config({"member": [{"name": "a"}], "serve": {},
                                    "horde": {"alt_judge": "a"}})
    assert not any("alt_judge" in i for i in issues)
    print("\u2713 test_validate_config_singular_role_and_alt_judge passed")


def test_load_config_rejects_errors():
    """A config with ERROR issues is refused instead of silently loaded."""
    fd, path = tempfile.mkstemp(suffix=".toml")
    os.close(fd)
    try:
        open(path, "w").write('[serve]\nmode = "bogus"\n[[member]]\nname = "a"\n')
        try:
            swarm.load_config(path)
        except ValueError as e:
            assert "Invalid serve mode" in str(e)
        else:
            raise AssertionError("expected ValueError")
    finally:
        os.unlink(path)
    print("\u2713 test_load_config_rejects_errors passed")


def test_serialize_toml_preserves_unknown_keys():
    """Unknown TOML keys survive a UI save/reload roundtrip."""
    cfg = {
        "llama": {"server_bin": "/bin/true", "future_llama": 7},
        "blackboard": {"path": "x.db", "retention_days": 0,
                       "future_bb": "keep"},
        "serve": {"host": "127.0.0.1", "mode": "ensemble",
                   "request_timeout": 42, "future_serve": True},
        "horde": {"cluster": "http://c", "future_horde": "keep"},
        "member": [{"name": "m", "url": "http://x",
                     "future_member": "keep"}],
    }
    text = swarm.serialize_toml(cfg, cfg["member"])
    fd, path = tempfile.mkstemp(suffix=".toml")
    os.close(fd)
    try:
        open(path, "w").write(text)
        loaded, _, _ = swarm.load_config(path)
        assert loaded["llama"]["future_llama"] == 7
        assert loaded["blackboard"]["future_bb"] == "keep"
        assert loaded["serve"]["request_timeout"] == 42
        assert loaded["serve"]["future_serve"] is True
        assert loaded["horde"]["future_horde"] == "keep"
        assert loaded["member"][0]["future_member"] == "keep"
    finally:
        os.unlink(path)
    print("\u2713 test_serialize_toml_preserves_unknown_keys passed")


def test_atomic_write():
    """Config writes are atomic and leave no temp files behind."""
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "swarm.toml"
        swarm.atomic_write(path, "a = 1\n")
        assert path.read_text() == "a = 1\n"
        swarm.atomic_write(path, "a = 2\n")
        assert path.read_text() == "a = 2\n"
        assert not list(Path(d).glob("*.tmp"))
    print("\u2713 test_atomic_write passed")


def test_onboarding_horde_keys():
    """Onboarding preserves the newer Horde and serve security keys."""
    src = (HERE / "onboarding.sh").read_text()
    for key in ("HORDE_CONTEXT_FIT", "HORDE_PRIORITY", "HORDE_NSFW",
                "HORDE_REQUIRE_UPFRONT_KUDOS", "api_token",
                "allow_remote_ui", "ALLOW_REMOTE_UI", "agent_tools"):
        assert key in src
    print("\u2713 test_onboarding_horde_keys passed")


def test_request_context_isolated_between_threads():
    """Request id and reasoning overrides do not leak between threads."""
    class M:
        reasoning = "auto"
        reasoning_style = "chat_template_kwargs"
    results = {}
    def worker(rid):
        with client.request_context(request_id=rid, serve_reasoning="on",
                                    request_reasoning="off"):
            results[rid] = (client.get_request_id(),
                            client.reasoning_fields(M()))
    threads = [threading.Thread(target=worker, args=(rid,))
               for rid in ("alpha", "beta")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert results["alpha"][0] == "alpha"
    assert results["beta"][0] == "beta"
    assert results["alpha"][1] == {"chat_template_kwargs":
                                    {"enable_thinking": False}}
    assert results["beta"][1] == results["alpha"][1]
    print("\u2713 test_request_context_isolated_between_threads passed")


def test_last_details_keyed_and_bounded():
    """UI details are keyed by request id and capped at 50 entries."""
    state = {}
    for i in range(60):
        rid = "r%d" % i
        server_mod.remember_details(state, rid, {"request_id": rid})
    assert len(state["details_by_rid"]) == 50
    assert "r0" not in state["details_by_rid"]
    assert server_mod.read_details(state, "r59")["request_id"] == "r59"
    assert server_mod.read_details(state)["request_id"] == "r59"
    print("\u2713 test_last_details_keyed_and_bounded passed")


def test_remote_management_allowance():
    """allow_remote_ui relaxes the loopback rule for management routes only."""
    off = {"serve": {}}
    on = {"serve": {"allow_remote_ui": True}}
    assert server_mod._management_allowed("127.0.0.1", off, "/api/config") is True
    assert server_mod._management_allowed("192.168.1.20", off, "/api/config") is False
    assert server_mod._management_allowed("192.168.1.20", on, "/api/config") is True
    assert server_mod._management_allowed("192.168.1.20", on, "/v1/models") is True
    print("\u2713 test_remote_management_allowance passed")


def test_query_and_cookie_token_auth():
    """UI query token, HttpOnly cookie, Bearer and X-API-Key all authenticate."""
    cfg = {"serve": {"api_token": "secret", "allow_remote_ui": True}}
    peer = "192.168.1.20"
    assert server_mod._remote_authorized(peer, {}, cfg) is False
    assert server_mod._remote_authorized(peer, {}, cfg,
                                         query_token="secret") is True
    assert server_mod._remote_authorized(peer, {}, cfg,
                                         query_token="wrong") is False
    assert server_mod._remote_authorized(
        peer, {"Cookie": "llswarm_token=secret"}, cfg) is True
    assert server_mod._remote_authorized(
        peer, {"Authorization": "Bearer secret"}, cfg) is True
    assert server_mod._remote_authorized(
        peer, {}, {"serve": {}}, query_token="secret") is False
    secure = server_mod._ui_cookie_header(
        "secret", {"X-Forwarded-Proto": "https"})
    assert "HttpOnly" in secure and "SameSite=Strict" in secure
    assert "Secure" in secure
    assert "Secure" not in server_mod._ui_cookie_header("secret", {})
    print("\u2713 test_query_and_cookie_token_auth passed")


def test_config_allow_remote_ui_roundtrip():
    """allow_remote_ui is validated and preserved across save/reload."""
    rows = [{"name": "m", "url": "http://x"}]
    cfg = {"llama": {}, "serve": {"host": "127.0.0.1", "port": 5100,
                                 "mode": "ensemble", "api_token": "x",
                                 "allow_remote_ui": True},
           "member": rows}
    text = swarm.serialize_toml(cfg, rows)
    assert "allow_remote_ui = true" in text
    fd, path = tempfile.mkstemp(suffix=".toml")
    os.close(fd)
    try:
        open(path, "w").write(text)
        loaded, _, _ = swarm.load_config(path)
        assert loaded["serve"]["allow_remote_ui"] is True
    finally:
        os.unlink(path)
    issues = swarm.validate_config({"member": rows, "serve":
                                    {"allow_remote_ui": "yes"}})
    assert any("allow_remote_ui" in i for i in issues)
    print("\u2713 test_config_allow_remote_ui_roundtrip passed")


if __name__ == "__main__":
    print("Running LLMSwarm tests...\n")
    
    test_msg_text()
    test_blackboard()
    test_blackboard_prune()
    test_blackboard_per_job_flush()
    test_validate_config()
    test_parse_subtasks()
    test_completion_messages()
    test_reasoning_fields()
    test_validate_config_agent_mode()
    test_metrics_tracking()
    test_member_horde_fields()
    test_config_horde_roundtrip()
    test_save_horde_member_roundtrip()
    test_messages_to_prompt()
    test_horde_text_generate()
    test_horde_text_generate_cancel_on_timeout()
    test_horde_pop_contract()
    test_raw_complete_forwards_genkey()
    test_chat_routes_horde_member()
    test_save_boot_fields_preserved()
    test_chat_preserves_http_error_for_horde_retry()
    test_cli_agent_mode_assigns_judge()
    test_public_config_redacts_secrets()
    test_remote_api_requires_token()
    test_execute_tool_scoped()
    test_show_details_uses_text_content()
    test_deadline_helpers_clamp_to_remaining()
    test_horde_stats_exposes_counters()
    test_horde_text_generate_cancel_on_fault()
    test_validate_config_singular_role_and_alt_judge()
    test_load_config_rejects_errors()
    test_serialize_toml_preserves_unknown_keys()
    test_atomic_write()
    test_onboarding_horde_keys()
    test_request_context_isolated_between_threads()
    test_last_details_keyed_and_bounded()
    test_remote_management_allowance()
    test_query_and_cookie_token_auth()
    test_config_allow_remote_ui_roundtrip()
    
    print("\n✓ All tests passed!")
