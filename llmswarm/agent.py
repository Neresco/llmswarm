"""Agent mode: each member runs an independent tool-using agent loop."""
import json
import shlex
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .client import chat, chat_stream, chat_with_tools, msg_text
from .fleet import RUNTIME


AGENT_SYSTEM = (
    "You are an independent agent in a parallel swarm. You have access to tools. "
    "Use them to investigate the task thoroughly. When you have enough information, "
    "provide your final answer as text (not a tool call). Be specific and cite findings."
)

MAX_AGENT_ITERATIONS = 10


TOOL_ALIASES = {
    "read_file": "read",
    "run_command": "bash",
    "execute": "bash",
    "list_directory": "ls",
    "write_file": "write",
    "search": "grep",
}


def _safe_path(path, root):
    p = Path(path or "")
    if not p.is_absolute():
        p = root / p
    p = p.resolve()
    if p != root and root not in p.parents:
        raise ValueError("path outside agent tool root")
    return p


def execute_tool(tool_name, arguments, cwd=None, allowed=None, root=None):
    """Run an explicitly allowed tool, confined to root. Returns result string."""
    tool_name = TOOL_ALIASES.get(tool_name, tool_name)
    allowed = set(allowed or ())
    if tool_name not in allowed:
        return f"Tool error: '{tool_name}' is not allowed. " \
               f"Allowed: {sorted(allowed) or 'none'}"
    root = Path(root or RUNTIME / "agent_work").resolve()
    print(f"[agent] tool={tool_name} args={str(arguments)[:200]}",
          file=sys.stderr)
    try:
        if tool_name == "read":
            path = _safe_path(arguments.get("path", ""), root)
            with open(path, "r") as f:
                return f.read()[:10000]
        if tool_name == "write":
            path = _safe_path(arguments.get("path", ""), root)
            path.parent.mkdir(parents=True, exist_ok=True)
            content = str(arguments.get("content", ""))
            with open(path, "w") as f:
                f.write(content)
            return f"Written {len(content)} bytes to {path}"
        if tool_name == "ls":
            path = _safe_path(arguments.get("path", "."), root)
            result = subprocess.run(
                ["ls", "-la", str(path)], capture_output=True, text=True,
                timeout=10, cwd=root)
            return result.stdout[:5000] or result.stderr[:5000]
        if tool_name == "grep":
            pattern = str(arguments.get("pattern", arguments.get("query", "")))
            path = _safe_path(arguments.get("path", "."), root)
            result = subprocess.run(
                ["grep", "-r", "-n", pattern, str(path)],
                capture_output=True, text=True, timeout=10, cwd=root)
            return result.stdout[:10000] or "(no matches)"
        if tool_name == "bash":
            argv = shlex.split(str(arguments.get("command", "")))
            if not argv:
                return "Tool error: empty command"
            result = subprocess.run(
                argv, capture_output=True, text=True, timeout=30, cwd=root)
            return (result.stdout + result.stderr)[:10000]
    except Exception as e:
        return f"Tool error: {e}"


def run_agent_member(fleet, name, messages, tools, timeout=300,
                     allowed=None, root=None):
    """Run a single member as an agent loop. Returns (final_text, tool_history)."""
    tool_history = []
    current_messages = list(messages)
    
    for iteration in range(MAX_AGENT_ITERATIONS):
        try:
            if timeout:
                final, tool_calls = chat_with_tools(fleet, name, current_messages,
                                                    timeout=timeout, params={"tools": tools})
            else:
                final, tool_calls = chat_with_tools(fleet, name, current_messages,
                                                    params={"tools": tools})
        except Exception as e:
            return f"[ERROR] {name} failed: {e}", tool_history
        
        if not tool_calls:
            # Member is done - returned text
            return final, tool_history
        
        # Member wants to use tools - execute them
        # Add assistant message with tool_calls
        assistant_msg = {"role": "assistant", "content": final or ""}
        assistant_msg["tool_calls"] = tool_calls
        current_messages.append(assistant_msg)
        
        # Execute each tool call
        for tc in tool_calls:
            tool_name = tc.get("function", {}).get("name", "")
            try:
                arguments = json.loads(tc.get("function", {}).get("arguments", "{}"))
            except json.JSONDecodeError:
                arguments = {}
            
            tool_call_id = tc.get("id", "")
            tool_history.append({"tool": tool_name, "args": arguments, "iteration": iteration})
            
            # Execute tool
            result = execute_tool(tool_name, arguments,
                                  allowed=allowed, root=root)
            
            # Add tool result message
            current_messages.append({
                "role": "tool",
                "tool_call_id": tool_call_id,
                "content": result,
            })
    
    # Max iterations reached
    return "[MAX ITERATIONS REACHED]", tool_history


def run_agent_swarm(fleet, bb, problem, member_names, judge, messages=None, tools=None,
                    member_timeout=None, history=None, stream_cb=None):
    """Agent mode: each member works independently with tools, judge merges results."""
    
    if messages is None:
        # Build messages from problem + history
        msgs = [{"role": "system", "content": AGENT_SYSTEM}]
        if history:
            history_text = "\n".join(f"{m.get('role','?')}: {msg_text(m)}" for m in history[-5:])
            msgs.append({"role": "system", "content": f"Previous context:\n{history_text}"})
        msgs.append({"role": "user", "content": problem})
        messages = msgs
    
    serve_cfg = getattr(fleet, "cfg", {}).get("serve", {})
    configured = serve_cfg.get("agent_tools") or []
    if isinstance(configured, str):
        configured = [t.strip() for t in configured.split(",") if t.strip()]
    allowed = set(configured)
    root = serve_cfg.get("agent_tool_root") or (RUNTIME / "agent_work")
    tool_defs = []
    for tool in tools or []:
        name = tool.get("function", {}).get("name") if isinstance(tool, dict) else None
        if name:
            name = TOOL_ALIASES.get(name, name)
        if name in allowed:
            tool_defs.append(tool)
    tools = tool_defs or None

    print(f"== agent swarm: {len(member_names)} members working independently ==")
    
    results = {}
    tool_histories = {}
    
    def run_one(name):
        text, history = run_agent_member(fleet, name, messages, tools,
                                         timeout=member_timeout or 300,
                                         allowed=allowed, root=root)
        return name, text, history
    
    with ThreadPoolExecutor(max_workers=len(member_names)) as ex:
        futures = {ex.submit(run_one, n): n for n in member_names}
        for f in futures:
            name, text, history = f.result()
            results[name] = text
            tool_histories[name] = history
            bb.put("agent_result", name, problem, text)
            print(f"-- [{name}] done ({len(history)} tool calls): {text[:150]}...")
    
    # Judge merges all results
    if judge:
        print(f"== judge ({judge}) merges {len(results)} agent results ==")
        combined_parts = []
        for name in results:
            text = results[name]
            hist = tool_histories.get(name, [])
            tools_used = ", ".join(set(h['tool'] for h in hist)) or "none"
            combined_parts.append(f"[{name}] (tools: {tools_used})\n{text[:3000]}")
        combined = "\n\n---\n\n".join(combined_parts) if results else "(no results)"
        
        agent_judge_msgs = [
            {"role": "system", "content": (
                "You are the judge of a parallel agent swarm. Each agent worked "
                "independently with tools. Merge their findings into one coherent "
                "answer. Discard errors and duplicates. Keep the best information.")},
            {"role": "user", "content": f"Problem: {problem}\n\nAgent results:\n{combined}"},
        ]
        if stream_cb:
            final = chat_stream(fleet, judge, agent_judge_msgs, stream_cb, temperature=0.2)
        else:
            final = chat(fleet, judge, agent_judge_msgs, temperature=0.2)
        bb.put("final", judge, problem, final)
        
        member_status = {
            "participated": list(results.keys()),
            "failed": [],
        }
        member_details = results
        return final, member_status, member_details
    
    # No judge - return combined
    final = "\n\n---\n\n".join(f"[{k}]\n{v}" for k, v in results.items())
    member_status = {"participated": list(results.keys()), "failed": []}
    return final, member_status, results


