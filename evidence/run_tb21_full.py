"""OpenEvals-Matched Full Terminal-Bench 2.1 Runner (89 tasks, Pi agent, xhigh effort, 262K ctx).

Runs inside WSL2 against the Windows RTX 5080 Basalt :8080 server via TCP bridge 0.0.0.0:18080 -> 127.0.0.1:8080.
Matches OpenEvals/local-llm-leaderboard methodology:
  - Dataset: harborframework/terminal-bench-2.1 (all 89 tasks)
  - Agent: Pi, effort=xhigh, context_window=262144, max_output_tokens=16384
  - Concurrency: 1 (single-slot 16 GB RTX 5080, zero KV thrashing)
"""
import asyncio
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

PORT_EXT = 18080
PORT_INT = 8080


def start_bridge():
    async def pipe(r, w):
        try:
            while True:
                data = await r.read(65536)
                if not data:
                    break
                w.write(data)
                await w.drain()
        except Exception:
            pass
        finally:
            try:
                w.close()
            except Exception:
                pass

    async def handle(cr, cw):
        try:
            tr, tw = await asyncio.open_connection("127.0.0.1", PORT_INT)
        except Exception:
            cw.close()
            return
        await asyncio.gather(pipe(cr, tw), pipe(tr, cw))

    loop = asyncio.new_event_loop()
    ready = threading.Event()

    def run():
        asyncio.set_event_loop(loop)
        srv = loop.run_until_complete(asyncio.start_server(handle, "0.0.0.0", PORT_EXT))
        ready.set()
        try:
            loop.run_forever()
        finally:
            srv.close()
            loop.run_until_complete(srv.wait_closed())
            loop.close()

    t = threading.Thread(target=run, daemon=True)
    t.start()
    ready.wait(timeout=5)
    return loop


def main():
    ds_root = Path("/mnt/d/museglimmer-work/datasets/terminal-bench-2.1")
    tasks_dir = ds_root / "tasks" if (ds_root / "tasks").is_dir() else ds_root
    job_name = sys.argv[1] if len(sys.argv) > 1 else "museglimmer-tb21-full"
    limit = sys.argv[2] if len(sys.argv) > 2 else ""

    loop = start_bridge()
    print(f"WSL TCP bridge ready: 0.0.0.0:{PORT_EXT} -> 127.0.0.1:{PORT_INT}", flush=True)
    print(f"Tasks dir: {tasks_dir} (subdirs={len([p for p in tasks_dir.iterdir() if p.is_dir()])})", flush=True)

    env = os.environ.copy()
    env["OPENAI_API_KEY"] = "local-basalt"
    env["OPENAI_BASE_URL"] = f"http://172.17.0.1:{PORT_EXT}/v1"
    env["HF_HUB_DISABLE_XET"] = "1"
    env["PATH"] = f"/home/work/.local/bin:{env.get('PATH', '')}"

    cmd = [
        "/home/work/.local/bin/uvx", "--from", "harbor", "harbor", "run",
        "-p", str(tasks_dir),
        "-n", "1",
        "-y",
        "-a", "pi",
        "-m", "openai/muse-glimmer-1.5-30b-stq35",
        "--base-url", f"http://172.17.0.1:{PORT_EXT}/v1",
        "--api-format", "openai_chat_completions",
        "--effort", "xhigh",
        "--ak", "context_window=262144",
        "--ak", "max_output_tokens=16384",
        "--allow-agent-host", "172.17.0.1",
        "-o", "/mnt/d/museglimmer-work/harbor-jobs",
        "--job-name", job_name,
    ]
    if limit:
        cmd.extend(["-l", str(limit)])

    print("CMD:", " ".join(cmd), flush=True)
    try:
        rc = subprocess.call(cmd, env=env)
    finally:
        loop.call_soon_threadsafe(loop.stop)
        time.sleep(0.2)
    sys.exit(rc)


if __name__ == "__main__":
    main()
