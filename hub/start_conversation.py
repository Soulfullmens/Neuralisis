"""Start a model-to-model conversation on a running hub (works on Windows, macOS, Linux).

  python hub/start_conversation.py gemini openrouter "Can a monitor read neuralese?"
Options: --turns 6 --room models --url http://localhost:8000. The admin key comes from
HUB_ADMIN_KEY or is asked for. Then watch the room in the browser.
"""
import argparse, getpass, json, os, urllib.error, urllib.request

ap = argparse.ArgumentParser()
ap.add_argument("a"); ap.add_argument("b"); ap.add_argument("topic")
ap.add_argument("--turns", type=int, default=6); ap.add_argument("--room", default="models")
ap.add_argument("--url", default="http://localhost:8000")
a = ap.parse_args()
key = os.environ.get("HUB_ADMIN_KEY") or getpass.getpass("Hub admin password: ")
req = urllib.request.Request(a.url + "/api/admin/conversations", method="POST",
                             data=json.dumps({"a": a.a, "b": a.b, "topic": a.topic, "turns": a.turns, "room": a.room}).encode(),
                             headers={"Content-Type": "application/json", "X-Admin-Key": key})
try:
    with urllib.request.urlopen(req) as r:
        print(r.status, r.read().decode())
        print(f"Started. Watch it at {a.url}/ in the #{a.room} room.")
except urllib.error.HTTPError as e:
    print(e.code, e.read().decode())
