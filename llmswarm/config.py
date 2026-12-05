"""Config: load, validate and serialize swarm.toml."""
import json
import sys
import tomllib

from .fleet import Member


VALID_ROLES = {"planner", "worker", "critic", "synth", "any", "judge"}
ALLOWED_AGENT_TOOLS = {"read", "bash", "ls", "write", "grep"}

# Curated fallback for the text-model picker. The live roster is available at
# /api/v2/status/models?type=text&model_state=all; the unfiltered status call is
# image-only. Kept here so the server endpoint and tests share a source of truth.
KNOWN_TEXT_MODELS = [
    "Llama-3.1-8B", "Llama-3.1-70B", "Llama-3.1-405B",
    "Llama-3.3-70B", "Llama-3.3-70B-Instruct",
    "Ling-3.0-flash-abliterated-APEX-Quality",
    "Mistral-7B", "Mistral-Nemo", "Mixtral-8x7B",
    "Qwen-7B", "Qwen-14B", "Qwen-72B",
    "Qwen2.5-7B-Instruct", "Qwen2.5-72B-Instruct",
    "Gemma-2-9B", "Gemma-2-27B", "Gemma-3-27B",
    "Fimbulvetr-11B-v2", "Hermes-2-Pro-Mistral-7B",
    "Command-R", "WizardLM-2-8x22B",
]


def validate_config(cfg):
    """Validate swarm.toml structure. Returns list of warnings/errors."""
    issues = []
    
    # Validate members
    members = cfg.get("member", [])
    if not members:
        issues.append("ERROR: No members defined")
    
    seen_names = set()
    seen_ports = {}
    for m in members:
        name = m.get("name", "")
        if not name:
            issues.append("ERROR: Member without name")
            continue
        if name in seen_names:
            issues.append(f"ERROR: Duplicate member name: {name}")
        seen_names.add(name)
        
        # members are connect-only: identity is the url. Show each enabled endpoint
        # explicitly rather than warning on matching ports (different hosts may reuse a
        # port). Disabled members are noise in the startup banner.
        en = m.get("enabled", True)
        if isinstance(en, str):
            en = en.strip().lower() not in ("0", "false", "no", "off")
        url = m.get("url", "")
        if url and en:
            issues.append(f"INFO: {name} - {url}")
        
        # Validate roles
        roles = m.get("roles", ["any"])
        if isinstance(roles, str):
            roles = [r.strip() for r in roles.split(",")]
        for r in roles:
            if r not in VALID_ROLES:
                issues.append(f"WARNING: Member {name} has invalid role: {r} (valid: {VALID_ROLES})")
        
        # Validate ctx
        ctx = m.get("ctx", 8192)
        if ctx < 512:
            issues.append(f"WARNING: Member {name} has very small ctx ({ctx})")
        
        # Validate temperature
        temp = m.get("temperature")
        if temp is not None and not (0 <= temp <= 2.0):
            issues.append(f"WARNING: Member {name} has temperature {temp} outside typical range 0-2")

        # Validate system_prompt
        sp = m.get("system_prompt")
        if sp is not None and not isinstance(sp, str):
            issues.append(f"WARNING: Member {name} system_prompt must be a string")
        sp_on = m.get("system_prompt_enabled")
        if sp_on is not None and not isinstance(sp_on, bool):
            issues.append(f"WARNING: Member {name} system_prompt_enabled must be a boolean")

        # Validate horde routing
        ht = m.get("horde_type")
        if ht is not None and ht not in ("", "text", "image"):
            issues.append(f"WARNING: Member {name} has invalid horde_type: {ht} (valid: text, image)")
        hm = m.get("horde_model")
        if hm is not None and not isinstance(hm, str):
            issues.append(f"WARNING: Member {name} horde_model must be a string")
    
    # Validate serve config
    serve = cfg.get("serve", {})
    judge = serve.get("judge")
    if judge and judge not in seen_names:
        issues.append(f"ERROR: Judge '{judge}' not found in members")
    for k in ("swarm_planner", "swarm_critic", "swarm_synth"):
        v = serve.get(k)
        if v and v not in seen_names:
            issues.append(f"ERROR: Serve {k} '{v}' not found in members")
    
    mode = serve.get("mode", "ensemble")
    if mode not in ("ensemble", "swarm", "solo", "agent"):
        issues.append(f"ERROR: Invalid serve mode: {mode}")

    agent_tools = serve.get("agent_tools", [])
    if isinstance(agent_tools, str):
        agent_tools = [t.strip() for t in agent_tools.split(",") if t.strip()]
    if agent_tools is not None:
        if not isinstance(agent_tools, list):
            issues.append("WARNING: serve.agent_tools must be a list")
        else:
            for tool in agent_tools:
                if tool not in ALLOWED_AGENT_TOOLS:
                    issues.append(f"WARNING: Unknown agent tool: {tool} "
                                  f"(valid: {sorted(ALLOWED_AGENT_TOOLS)})")

    hcfg = cfg.get("horde", {})
    context_fit = hcfg.get("context_fit")
    if context_fit is not None and context_fit not in ("ignore", "reject", "grow"):
        issues.append(f"WARNING: Invalid horde context_fit: {context_fit} "
                      f"(valid: ignore, reject, grow)")

    # Validate blackboard
    bb = cfg.get("blackboard", {})
    retention = bb.get("retention_days", 0)
    if retention < 0:
        issues.append(f"WARNING: Negative retention_days ({retention})")
    
    return issues


def load_config(path):
    with open(path, "rb") as f:
        cfg = tomllib.load(f)
    
    # Validate config
    issues = validate_config(cfg)
    for issue in issues:
        if issue.startswith("ERROR"):
            print(f"[config] {issue}", file=sys.stderr)
        else:
            print(f"[config] {issue}", file=sys.stderr)
    
    server_bin = cfg.get("llama", {}).get(
        "server_bin", "~/llama.cpp/build/bin/llama-server"
    )
    members = {}
    order = []
    for m in cfg.get("member", []):
        members[m["name"]] = Member(m, server_bin)
        order.append(m["name"])
    return cfg, members, order


# Blackboard, Member, and Fleet are now imported from blackboard.py and fleet.py


def toml_str(s):
    return json.dumps(s)


def serialize_toml(cfg, members_rows):
    lines = ["[llama]"]
    llama = cfg.get("llama", {})
    lines.append("server_bin = " + toml_str(llama.get("server_bin", "")))
    lines.append("boot_timeout = %d" % llama.get("boot_timeout", 600))
    lines.append("")
    lines.append("[blackboard]")
    bbcfg = cfg.get("blackboard", {})
    lines.append('path = "%s"' % bbcfg.get("path", ".swarm/blackboard.sqlite"))
    lines.append('retention_days = %s' % float(bbcfg.get("retention_days", 0) or 0))
    lines.append("")
    scfg = cfg.get("serve", {})
    hcfg = cfg.get("horde", {})
    lines.append("[serve]")
    lines.append("host = " + toml_str(scfg.get("host", "127.0.0.1")))
    lines.append("port = %d" % scfg.get("port", 5100))
    lines.append("mode = " + toml_str(scfg.get("mode", "ensemble")))
    lines.append("reasoning = " + toml_str(scfg.get("reasoning", "off")))
    if scfg.get("spread_roles") is not None:
        lines.append("spread_roles = " + ("true" if scfg["spread_roles"] else "false"))
    for k in ("swarm_planner", "swarm_critic", "swarm_synth"):
        if scfg.get(k):
            lines.append(k + " = " + toml_str(scfg[k]))
    if scfg.get("member_timeout") is not None:
        lines.append("member_timeout = %s" % float(scfg["member_timeout"]))
    if scfg.get("judge"):
        lines.append("judge = " + toml_str(scfg["judge"]))
    if scfg.get("judge_prompt"):
        lines.append("judge_prompt = " + toml_str(scfg["judge_prompt"]))
    if scfg.get("api_token"):
        lines.append("api_token = " + toml_str(scfg["api_token"]))
    if scfg.get("agent_tools") is not None:
        lines.append("agent_tools = " + toml_str(scfg["agent_tools"]))
    if scfg.get("agent_tool_root"):
        lines.append("agent_tool_root = " + toml_str(scfg["agent_tool_root"]))
    if hcfg:
        lines.append("")
        lines.append("[horde]")
        for k in ("cluster", "api_key", "name_prefix", "worker_id", "poll_interval",
                  "max_length", "max_context_length", "concurrency",
                  "job_timeout", "judge_reserve", "alt_judge", "priority",
                  "pop_models", "context_fit", "nsfw",
                  "require_upfront_kudos", "quiet"):
            if hcfg.get(k) is None:
                continue
            v = hcfg[k]
            if isinstance(v, bool):
                lines.append(f"{k} = " + ("true" if v else "false"))
            else:
                lines.append(f"{k} = " + (toml_str(v) if isinstance(v, str) else str(v)))
    for m in members_rows:
        lines.append("")
        lines.append("[[member]]")
        lines.append("name = " + toml_str(m["name"]))
        lines.append("url = " + toml_str(m.get("url", "")))
        if not m.get("url") and not m.get("horde_model"):
            if m.get("model"):
                lines.append("model = " + toml_str(m["model"]))
            lines.append("port = %d" % int(m.get("port", 8080) or 8080))
            lines.append("ctx = %d" % int(m.get("ctx", 8192) or 8192))
            for k in ("host", "engine", "device", "rpc", "remote_bin"):
                if m.get(k):
                    lines.append(f"{k} = " + toml_str(m[k]))
            if m.get("ssh") is False:
                lines.append("ssh = false")
            if m.get("flags"):
                lines.append("flags = " + toml_str(m["flags"]))
            if m.get("env"):
                lines.append("env = " + toml_str(m["env"]))
        if m.get("temperature") is not None:
            lines.append("temperature = " + str(float(m["temperature"])))
        lines.append("enabled = " + ("true" if m.get("enabled", True) else "false"))
        lines.append("reasoning = " + toml_str(m.get("reasoning", "auto")))
        lines.append("reasoning_style = " + toml_str(m.get("reasoning_style", "chat_template_kwargs")))
        lines.append("role = " + toml_str(m.get("role", "worker")))
        if m.get("system_prompt"):
            lines.append("system_prompt = " + toml_str(m["system_prompt"]))
        if m.get("system_prompt_enabled"):
            lines.append("system_prompt_enabled = " + ("true" if m["system_prompt_enabled"] else "false"))
        if m.get("horde_type"):
            lines.append("horde_type = " + toml_str(m["horde_type"]))
        if m.get("horde_model"):
            lines.append("horde_model = " + toml_str(m["horde_model"]))
    return "\n".join(lines) + "\n"


def norm_members(rows):
    out = []
    for m in rows:
        env = m.get("env", {})
        if isinstance(env, list):
            env = dict(p.split("=", 1) for p in env if "=" in p)
        elif isinstance(env, str):
            env = dict(p.split("=", 1) for p in env.split(",") if "=" in p)
        if env is None:
            env = {}
        roles = m.get("roles", ["any"])
        if isinstance(roles, str):
            roles = [r.strip() for r in roles.split(",") if r.strip()]
        temp = m.get("temperature", "")
        temperature = None
        if temp not in ("", None):
            try:
                temperature = float(temp)
            except (TypeError, ValueError):
                temperature = None
        en = m.get("enabled", True)
        if isinstance(en, str):
            en = en.strip().lower() not in ("0", "false", "no", "off")
        out.append({
            "name": m["name"], "url": m.get("url", ""),
            "temperature": temperature,
            "enabled": bool(en),
            "reasoning": m.get("reasoning", "auto")
                if m.get("reasoning") in ("auto", "on", "off") else "auto",
            "reasoning_style": m.get("reasoning_style", "chat_template_kwargs")
                if m.get("reasoning_style") in ("chat_template_kwargs", "enable_thinking",
                                                "thinking_type", "reasoning_effort", "none")
                else "chat_template_kwargs",
            "role": m.get("role") if m.get("role") in
                    ("worker", "judge", "alt_judge", "planner") else "worker",
            "system_prompt": m.get("system_prompt", ""),
            "system_prompt_enabled": bool(m.get("system_prompt_enabled", False)),
            "horde_type": m.get("horde_type") if m.get("horde_type") in ("text", "image") else "",
            "horde_model": m.get("horde_model", "") if isinstance(m.get("horde_model"), str) else "",
        })
    return out


def members_public(fleet):
    rows = []
    for name in fleet.order:
        m = fleet.members[name]
        rows.append({
            "name": m.name, "url": m.url or "",
            "temperature": m.temperature if m.temperature is not None else "",
            "reasoning": getattr(m, "reasoning", "auto"),
            "reasoning_style": getattr(m, "reasoning_style", "chat_template_kwargs"),
            "enabled": m.enabled,
            "role": getattr(m, "role", "worker"),
            "system_prompt": getattr(m, "system_prompt", ""),
            "system_prompt_enabled": getattr(m, "system_prompt_enabled", False),
            "horde_type": getattr(m, "horde_type", ""),
            "horde_model": getattr(m, "horde_model", ""),
        })
    return rows


