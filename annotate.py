#!/usr/bin/env python3
"""Local web UI for annotating lift videos against the error taxonomy.

Serves a single-page tool on http://localhost:8765 : video on top, controls
below - pick the lift, toggle the errors that occurred, confirm. Writes
directly to data/labels.csv (same format as `python taxonomy.py init`).

No dependencies beyond the standard library. Videos are streamed from data/
with HTTP Range support so seeking works in the browser.

Keyboard: Q/W/E lift · 1-7 cycle error (absent -> present -> not visible)
          Enter confirm · ←/→ prev/next video · Space play/pause · S speed

Usage:
    python annotate.py [--port 8765]
"""

import argparse
import csv
import json
import re
import sys
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from taxonomy import (
    ABSENT,
    DATA_DIR,
    ERROR_IDS,
    GT_VALUES,
    LABELS_COLUMNS,
    LABELS_CSV,
    LIFT_OF,
    LIFTS,
    TAXONOMY,
    init_labels_csv,
)

ANGLES = ["", "front", "side", "rear", "45_front_left", "45_front_right"]


# ---------------------------------------------------------------------------
# CSV state (read leniently - rows may be half-annotated)
# ---------------------------------------------------------------------------


def read_rows() -> list[dict]:
    with LABELS_CSV.open(encoding="utf-8", newline="") as f:
        return [
            {col: (row.get(col) or "").strip() for col in LABELS_COLUMNS}
            for row in csv.DictReader(f)
        ]


def write_rows(rows: list[dict]) -> None:
    with LABELS_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=LABELS_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def apply_annotation(rows: list[dict], payload: dict) -> None:
    """Update one video's row from the UI payload and persist the file."""
    label = payload["label"]
    if label not in LIFTS:
        raise ValueError(f"unknown lift: {label}")
    errors = payload.get("errors") or {}
    for row in rows:
        if row["video"] != payload["video"]:
            continue
        row["label"] = label
        row["angle"] = payload.get("angle", "")
        for eid in ERROR_IDS:
            if LIFT_OF[eid] != label:
                row[eid] = ""  # structurally not applicable
                continue
            value = errors.get(eid, ABSENT) or ABSENT
            if value not in GT_VALUES:
                raise ValueError(f"bad value for {eid}: {value}")
            row[eid] = value
        write_rows(rows)
        return
    raise ValueError(f"unknown video: {payload['video']}")


# ---------------------------------------------------------------------------
# HTTP server
# ---------------------------------------------------------------------------


class Handler(BaseHTTPRequestHandler):
    rows: list[dict] = []  # shared, assigned in main()

    def log_message(self, fmt, *args):  # quiet
        pass

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
        elif self.path == "/api/state":
            state = {
                "lifts": LIFTS,
                "taxonomy": {
                    lift: [
                        {"id": eid, "track": track, "desc": desc}
                        for eid, track, desc in TAXONOMY[lift]
                    ]
                    for lift in LIFTS
                },
                "angles": ANGLES,
                "videos": self.rows,
            }
            self._send(200, json.dumps(state).encode("utf-8"), "application/json")
        elif self.path.startswith("/video/"):
            self._serve_video(self.path[len("/video/"):])
        else:
            self._send(404, b"not found", "text/plain")

    def _serve_video(self, name: str) -> None:
        # Only serve files that are actually in the annotation list.
        if not any(r["video"] == name for r in self.rows):
            self._send(404, b"unknown video", "text/plain")
            return
        path = DATA_DIR / name
        data = path.read_bytes()
        start, end = 0, len(data) - 1
        range_header = self.headers.get("Range")
        match = re.match(r"bytes=(\d*)-(\d*)", range_header or "")
        if match and (match.group(1) or match.group(2)):
            if match.group(1):
                start = int(match.group(1))
                if match.group(2):
                    end = min(int(match.group(2)), end)
            else:  # suffix range: last N bytes
                start = max(0, len(data) - int(match.group(2)))
            chunk = data[start:end + 1]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
        else:
            chunk = data
            self.send_response(200)
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Type", "video/mp4")
        self.send_header("Content-Length", str(len(chunk)))
        self.end_headers()
        self.wfile.write(chunk)

    def do_POST(self):
        if self.path != "/api/save":
            self._send(404, b"not found", "text/plain")
            return
        length = int(self.headers.get("Content-Length", 0))
        try:
            payload = json.loads(self.rfile.read(length))
            apply_annotation(self.rows, payload)
        except (ValueError, KeyError, json.JSONDecodeError) as e:
            self._send(400, str(e).encode("utf-8"), "text/plain")
            return
        self._send(200, b'{"ok": true}', "application/json")


# ---------------------------------------------------------------------------
# Page (single file, no external assets - works offline)
# ---------------------------------------------------------------------------

PAGE = r"""<!doctype html>
<html lang="hr">
<head>
<meta charset="utf-8">
<title>MIPRO anotator</title>
<style>
:root {
  --bg: #0e1012; --panel: #16191c; --panel2: #1c2024; --line: #2a2f34;
  --ink: #e8e6e1; --dim: #8a9099; --red: #e5484d; --red-dim: #3a1518;
  --amber: #f5a524; --amber-dim: #3a2c10; --green: #46a758;
  --mono: "Cascadia Mono", Consolas, monospace;
}
* { box-sizing: border-box; margin: 0; }
html, body { height: 100%; }
body {
  background: var(--bg); color: var(--ink);
  font-family: Bahnschrift, "DIN Alternate", "Arial Narrow", sans-serif;
  display: flex; flex-direction: column; overflow: hidden;
  background-image: repeating-linear-gradient(45deg,
    transparent 0 14px, rgba(255,255,255,.012) 14px 15px);
}

/* ---- top 2/3: video ---- */
#stage {
  flex: 2 1 0; min-height: 0; display: flex; align-items: center;
  justify-content: center; gap: 16px; padding: 14px;
  border-bottom: 1px solid var(--line); position: relative;
}
video { max-height: 100%; max-width: min(70vw, 100%); background: #000;
        border: 1px solid var(--line); }
#filmstrip {
  position: absolute; left: 14px; top: 14px; bottom: 14px; width: 190px;
  display: flex; flex-direction: column; gap: 2px; overflow-y: auto;
  scrollbar-width: thin;
}
#filmstrip button {
  all: unset; cursor: pointer; display: flex; align-items: center; gap: 7px;
  padding: 6px 8px; font: 12px var(--mono); color: var(--dim);
  border-left: 3px solid var(--line);
}
#filmstrip button:hover { background: var(--panel); }
#filmstrip .fs-num { opacity: .55; min-width: 3ch; text-align: right; }
#filmstrip .fs-lift {
  font-size: 10px; letter-spacing: .08em; padding: 1px 4px; border-radius: 2px;
  border: 1px solid var(--line); color: var(--dim);
}
#filmstrip .fs-lift.sq { color: #7aa2f7; border-color: #33456e; }
#filmstrip .fs-lift.bp { color: #e0879e; border-color: #5c3040; }
#filmstrip .fs-lift.dl { color: #4fd6be; border-color: #1f5449; }
#filmstrip .fs-name { flex: 1; overflow: hidden; text-overflow: ellipsis;
                      white-space: nowrap; }
#filmstrip .fs-chk { color: var(--green); }
#filmstrip button.done { border-left-color: var(--green); color: var(--ink); }
#filmstrip button.cur { background: var(--panel2); color: #fff;
                        border-left-color: var(--red); }
#speed { position: absolute; right: 14px; top: 14px; display: flex; gap: 4px; }
#speed button {
  all: unset; cursor: pointer; font: 12px var(--mono); color: var(--dim);
  padding: 4px 9px; border: 1px solid var(--line); background: var(--panel);
}
#speed button.on { color: var(--amber); border-color: var(--amber); }

/* ---- bottom 1/3: controls ---- */
#panel { flex: 1 1 0; min-height: 0; display: flex; flex-direction: column;
         padding: 12px 16px 14px; gap: 10px; }
#row1 { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
.lift {
  all: unset; cursor: pointer; padding: 8px 22px; letter-spacing: .12em;
  font-size: 15px; text-transform: uppercase; color: var(--dim);
  border: 1px solid var(--line); background: var(--panel);
}
.lift.on { color: #fff; border-color: var(--ink); background: var(--panel2);
           box-shadow: inset 0 -3px 0 var(--red); }
.key { font: 10px var(--mono); color: var(--dim); border: 1px solid var(--line);
       padding: 1px 4px; margin-left: 7px; border-radius: 2px; }
select, input[type=text] {
  background: var(--panel); color: var(--ink); border: 1px solid var(--line);
  padding: 7px 8px; font: 13px var(--mono);
}
#progress { font: 12px var(--mono); color: var(--dim); margin-left: auto; }
#progress b { color: var(--green); }

#errors { display: flex; flex-wrap: wrap; gap: 8px; align-content: flex-start;
          flex: 1; min-height: 0; overflow-y: auto; }
.err {
  all: unset; cursor: pointer; position: relative; padding: 9px 12px 9px 34px;
  border: 1px solid var(--line); background: var(--panel); min-width: 200px;
  flex: 0 1 auto;
}
.err .light {
  position: absolute; left: 11px; top: 50%; transform: translateY(-50%);
  width: 12px; height: 12px; border-radius: 50%;
  background: #23272b; border: 1px solid var(--line);
}
.err .name { font-size: 14px; letter-spacing: .02em; }
.err .track { font: 9px var(--mono); color: var(--dim); margin-left: 6px;
              letter-spacing: .15em; }
.err.present { border-color: var(--red); background: var(--red-dim); }
.err.present .light { background: var(--red); border-color: var(--red);
                      box-shadow: 0 0 8px var(--red); }
.err.nv { border-color: var(--amber); background: var(--amber-dim); }
.err.nv .light { background: var(--amber); border-color: var(--amber);
                 box-shadow: 0 0 8px var(--amber); }

#row3 { display: flex; gap: 10px; align-items: center; }
#confirm {
  all: unset; cursor: pointer; padding: 11px 34px; text-transform: uppercase;
  letter-spacing: .18em; font-size: 15px; color: #fff;
  background: linear-gradient(180deg, #2f7d3f, #256632);
  border: 1px solid var(--green);
}
#confirm:hover { filter: brightness(1.15); }
#nav button { all: unset; cursor: pointer; color: var(--dim); padding: 10px 16px;
              border: 1px solid var(--line); font: 14px var(--mono); }
#toast { font: 13px var(--mono); color: var(--green); opacity: 0;
         transition: opacity .25s; }
#toast.show { opacity: 1; }
#hint { font: 11px var(--mono); color: var(--dim); margin-left: auto; }
</style>
</head>
<body>
<div id="stage">
  <div id="filmstrip"></div>
  <video id="vid" controls loop autoplay muted playsinline></video>
  <div id="speed">
    <button data-r="0.25">.25x</button>
    <button data-r="0.5">.5x</button>
    <button data-r="1" class="on">1x</button>
  </div>
</div>
<div id="panel">
  <div id="row1">
    <span id="liftBtns"></span>
    <select id="angle"></select>
    <span id="progress"></span>
  </div>
  <div id="errors"></div>
  <div id="row3">
    <span id="nav">
      <button id="prev">&#8592;</button>
      <button id="next">&#8594;</button>
    </span>
    <button id="confirm">Potvrdi &#9166;</button>
    <span id="toast">spremljeno &#10003;</span>
    <span id="hint">Q/W/E dizanje &middot; 1-7 greska &middot; Enter potvrdi &middot; &#8592;&#8594; video &middot; S brzina</span>
  </div>
</div>
<script>
"use strict";
let S = null;          // /api/state payload
let idx = 0;           // current video index
let cur = {};          // {error_id: "present"|"not_visible"} for current video
let lift = null;
const $ = id => document.getElementById(id);
const CYCLE = {"": "present", "present": "not_visible", "not_visible": ""};
const LIFT_KEYS = {q: 0, w: 1, e: 2};
const LIFT_HR = {squat: "&#268;u&#269;anj", bench_press: "Ben&#269;", deadlift: "Deadlift"};
const LIFT_TAG = {squat: "SQ", bench_press: "BP", deadlift: "DL"};

function isDone(row) {
  if (!S.lifts.includes(row.label)) return false;
  return S.taxonomy[row.label].every(e => row[e.id] !== "");
}

function load(i) {
  idx = (i + S.videos.length) % S.videos.length;
  const row = S.videos[idx];
  lift = S.lifts.includes(row.label) ? row.label : null;
  cur = {};
  if (lift) for (const e of S.taxonomy[lift])
    if (row[e.id] === "present" || row[e.id] === "not_visible") cur[e.id] = row[e.id];
  $("vid").src = "/video/" + encodeURIComponent(row.video);
  $("vid").playbackRate = +document.querySelector("#speed .on").dataset.r;
  $("angle").value = row.angle || "";
  render();
}

function render() {
  const row = S.videos[idx];
  $("liftBtns").innerHTML = S.lifts.map((l, i) =>
    `<button class="lift ${l === lift ? "on" : ""}" data-l="${l}">` +
    `${LIFT_HR[l]}<span class="key">${"QWE"[i]}</span></button>`).join("");
  for (const b of document.querySelectorAll(".lift"))
    b.onclick = () => { if (lift !== b.dataset.l) { lift = b.dataset.l; cur = {}; render(); } };

  $("errors").innerHTML = !lift ? '<span style="color:var(--dim)">Odaberi dizanje (Q/W/E)</span>'
    : S.taxonomy[lift].map((e, i) => {
      const v = cur[e.id] || "";
      const cls = v === "present" ? "present" : v === "not_visible" ? "nv" : "";
      const short = e.id.replace(/^(sq|bp|dl)_(ipf|tech)_/, "").replace(/_/g, " ");
      return `<button class="err ${cls}" data-e="${e.id}" title="${e.desc}">` +
        `<span class="light"></span><span class="name">${short}</span>` +
        `<span class="track">${e.track.toUpperCase()}</span>` +
        `<span class="key">${i + 1}</span></button>`;
    }).join("");
  for (const b of document.querySelectorAll(".err"))
    b.onclick = () => cycle(b.dataset.e);

  const done = S.videos.filter(isDone).length;
  $("progress").innerHTML = `<b>${done}</b>/${S.videos.length} anotirano`;
  $("filmstrip").innerHTML = S.videos.map((r, i) => {
    const done = isDone(r);
    const tag = LIFT_TAG[r.label] || "?";
    const base = r.video.replace(/\.[^.]+$/, "");
    const name = base.length > 12 ? base.slice(0, 11) + "&#8230;" : base;
    return `<button class="${i === idx ? "cur" : done ? "done" : ""}"` +
      ` data-i="${i}" title="${r.video}">` +
      `<span class="fs-num">${i + 1}</span>` +
      `<span class="fs-lift ${tag === "?" ? "" : tag.toLowerCase()}">${tag}</span>` +
      `<span class="fs-name">${name}</span>` +
      `${done ? '<span class="fs-chk">&#10003;</span>' : ""}</button>`;
  }).join("");
  for (const b of document.querySelectorAll("#filmstrip button"))
    b.onclick = () => load(+b.dataset.i);
  const curBtn = document.querySelector("#filmstrip .cur");
  if (curBtn) curBtn.scrollIntoView({ block: "nearest" });
}

function cycle(eid) {
  const next = CYCLE[cur[eid] || ""];
  if (next) cur[eid] = next; else delete cur[eid];
  render();
}

async function save() {
  if (!lift) return;
  const row = S.videos[idx];
  const payload = { video: row.video, label: lift, angle: $("angle").value,
                    errors: cur };
  const resp = await fetch("/api/save", { method: "POST", body: JSON.stringify(payload) });
  if (!resp.ok) { alert(await resp.text()); return; }
  row.label = lift; row.angle = payload.angle;
  for (const e of S.taxonomy[lift]) row[e.id] = cur[e.id] || "absent";
  for (const eid in row) if (eid.match(/^(sq|bp|dl)_/) && !S.taxonomy[lift].some(e => e.id === eid))
    row[eid] = "";
  $("toast").classList.add("show");
  setTimeout(() => $("toast").classList.remove("show"), 1200);
  const nextUndone = S.videos.findIndex((r, i) => i > idx && !isDone(r));
  load(nextUndone !== -1 ? nextUndone : idx + 1);
}

document.addEventListener("keydown", ev => {
  if (ev.target.tagName === "INPUT") { if (ev.key === "Escape") ev.target.blur(); return; }
  const k = ev.key.toLowerCase();
  if (k in LIFT_KEYS) { const l = S.lifts[LIFT_KEYS[k]];
    if (lift !== l) { lift = l; cur = {}; render(); } }
  else if (/^[1-9]$/.test(k) && lift) {
    const e = S.taxonomy[lift][+k - 1]; if (e) cycle(e.id);
  }
  else if (k === "enter") save();
  else if (k === "arrowleft") load(idx - 1);
  else if (k === "arrowright") load(idx + 1);
  else if (k === " ") { ev.preventDefault();
    const v = $("vid"); v.paused ? v.play() : v.pause(); }
  else if (k === "s") {
    const btns = [...document.querySelectorAll("#speed button")];
    const i = btns.findIndex(b => b.classList.contains("on"));
    btns[i].classList.remove("on");
    const nb = btns[(i + 1) % btns.length];
    nb.classList.add("on"); $("vid").playbackRate = +nb.dataset.r;
  }
});
for (const b of document.querySelectorAll("#speed button"))
  b.onclick = () => { document.querySelector("#speed .on").classList.remove("on");
    b.classList.add("on"); $("vid").playbackRate = +b.dataset.r; };
$("confirm").onclick = save;
$("prev").onclick = () => load(idx - 1);
$("next").onclick = () => load(idx + 1);

fetch("/api/state").then(r => r.json()).then(state => {
  S = state;
  $("angle").innerHTML = S.angles.map(a =>
    `<option value="${a}">${a || "kut?"}</option>`).join("");
  const first = S.videos.findIndex(r => !isDone(r));
  load(first !== -1 ? first : 0);
});
</script>
</body>
</html>
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    init_labels_csv()  # pick up any new videos dropped into data/
    Handler.rows = read_rows()
    if not Handler.rows:
        print("Nema videa u data/ - ubaci klipove pa pokreni ponovno.", file=sys.stderr)
        return 1

    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    url = f"http://localhost:{args.port}"
    print(f"Anotator: {url}  (Ctrl+C za kraj)", file=sys.stderr)
    if not args.no_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nKraj.", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
