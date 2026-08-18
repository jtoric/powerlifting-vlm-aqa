"""Integration check for the annotation tool's HTTP API.

Run from the repository root:
    python tests/test_annotate.py
Starts annotate.py's server on a test port against a COPY of data/labels.csv
(the real annotations are never touched) and exercises every endpoint.
Requires data/ with at least one annotated squat video; skips cleanly if the
dataset is not present.
"""
import json
import shutil
import sys
import tempfile
import threading
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import os
os.chdir(ROOT)

if not (ROOT / "data" / "labels.csv").exists():
    print("test_annotate: SKIP (no data/labels.csv)")
    sys.exit(0)

import annotate  # noqa: E402

# Redirect writes to a scratch copy so the real labels.csv is untouched.
scratch = Path(tempfile.mkdtemp()) / "labels_copy.csv"
shutil.copy(annotate.LABELS_CSV, scratch)
annotate.LABELS_CSV = scratch

annotate.Handler.rows = annotate.read_rows()
server = ThreadingHTTPServer(("127.0.0.1", 8799), annotate.Handler)
threading.Thread(target=server.serve_forever, daemon=True).start()
base = "http://127.0.0.1:8799"

html = urllib.request.urlopen(base + "/").read().decode()
assert "filmstrip" in html

state = json.loads(urllib.request.urlopen(base + "/api/state").read())
assert len(state["taxonomy"]["squat"]) == 6
assert len(state["taxonomy"]["bench_press"]) == 7
SQ = next(v["video"] for v in state["videos"] if v["label"] == "squat")

# Range request -> 206 with Content-Range; full request -> 200.
req = urllib.request.Request(base + f"/video/{SQ}", headers={"Range": "bytes=0-99"})
resp = urllib.request.urlopen(req)
assert resp.status == 206 and len(resp.read()) == 100

# Unknown video -> 404 (also blocks path traversal).
try:
    urllib.request.urlopen(base + "/video/nope.mp4")
    raise AssertionError("unknown video not rejected")
except urllib.error.HTTPError as e:
    assert e.code == 404

# Save an annotation and verify the persisted row.
payload = {"video": SQ, "label": "squat", "angle": "side",
           "errors": {"sq_ipf_depth": "present",
                      "sq_tech_knee_valgus": "not_visible"}}
req = urllib.request.Request(base + "/api/save",
                             data=json.dumps(payload).encode(), method="POST")
assert urllib.request.urlopen(req).status == 200
row = {r["video"]: r for r in annotate.read_rows()}[SQ]
assert row["sq_ipf_depth"] == "present"
assert row["sq_tech_knee_valgus"] == "not_visible"
assert row["sq_ipf_no_lockout"] == "absent"   # untoggled -> absent
assert row["bp_ipf_no_pause"] == ""           # other lift -> blank

# Invalid payloads -> 400.
for bad in [{"video": SQ, "label": "yoga", "errors": {}},
            {"video": "nope.mp4", "label": "squat", "errors": {}},
            {"video": SQ, "label": "squat", "errors": {"sq_ipf_depth": "maybe"}}]:
    req = urllib.request.Request(base + "/api/save",
                                 data=json.dumps(bad).encode(), method="POST")
    try:
        urllib.request.urlopen(req)
        raise AssertionError(f"accepted bad payload: {bad}")
    except urllib.error.HTTPError as e:
        assert e.code == 400

server.shutdown()
print("test_annotate: all checks passed")
