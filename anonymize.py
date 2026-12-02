#!/usr/bin/env python3
"""Blur the head of every person in the clips and figures before public release.

Heads are located from body pose (YOLO11-pose), not with a face detector, because
face detectors miss most faces in this footage: profile views, a lifter lying on
the bench seen from below, a head bowed over a deadlift bar. Each person gets up
to two independent head boxes, and both are blurred:

  1. around the head keypoints (nose, eyes, ears), when they are plausible;
  2. anatomically, on the extension of the hips-to-shoulders line, which also
     works when the head is turned away and its keypoints are missed.

Every person in the frame is blurred, not only the lifter (spotters, people in
the background and mirror reflections did not consent). Pose runs on every
frame, and each frame also takes the head boxes of its neighbours within
+-HOLD frames, so a detection dropout of a few frames does not expose a face.

The bench press is the exception: a lifter lying on the bench is a pose the
model was hardly trained on, so it often misses the head or puts a head box on
the hips. For bench clips `anonymize_regions.csv` gives, per clip, a manual
`head` region (always blurred) and a `keep` region over the lifter's torso,
hips and thighs (pose head boxes centred there are dropped, so a bench fault
such as a butt lift stays visible). The regions are fractions of the first
frame and follow camera movement, estimated by phase correlation against that
frame. Spotters and people in the background still go through pose.

The blur is a coarse mosaic followed by a strong Gaussian blur inside an
ellipse, so the face cannot be recovered and the body, the bar and the bench
stay untouched. Output keeps the dataset standard: same resolution, 30 fps
H.264 (CRF 23), no audio.

A person the pose model does not find at all (heavily blurred, almost out of
frame) is not blurred, so check the output with the `review` contact sheets
before publishing.

Figures and stills made from the clips are rebuilt from the blurred clips
(`figure`): every tile is matched to its frame in the original clip and
replaced by the same frame of the blurred clip.

Needs ultralytics, opencv-python and ffmpeg on PATH, plus YOLO11-pose weights
(`yolo11s-pose.pt`, pass --model or put it next to this script).

Usage:
    python anonymize.py videos data_unblurred data            # all clips, src -> dst
    python anonymize.py videos data_unblurred data --only sq001.mp4,bp002.mp4
    python anonymize.py videos data_unblurred data --part 0/3  # 1 of 3 parallel workers
    python anonymize.py regions data_unblurred review_sheets/regions   # check anonymize_regions.csv
    python anonymize.py review data review_sheets --report "data_unblurred/anonymize_report*.csv"
    python anonymize.py figure orig.jpg out.jpg --clips sqstaged025,bpstaged026 --tile 512
"""

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HEAD_KP = [0, 1, 2, 3, 4]   # COCO: nose, eyes, ears
L_SHOULDER, R_SHOULDER, L_HIP, R_HIP = 5, 6, 11, 12
MIN_HEAD_CONF = 0.15
MIN_BODY_CONF = 0.4
PERSON_CONF = 0.15          # low on purpose: a missed face is worse than a spurious blur
HOLD = 4                    # frames before/after whose head boxes are also applied
CRF = 23
FPS = 30
REGIONS = Path(__file__).with_name("anonymize_regions.csv")


def load_regions(path: Path = REGIONS) -> dict:
    """Manual regions per clip, as fractions of the first frame: {video: {"head": [...], "keep": [...]}}.

    Pose is unreliable for a lifter lying on the bench, above all filmed from the feet: it
    misses the face or puts the "head" on the hips or knees. For the bench press the lifter's
    head therefore comes from a manual box ("head", blurred on every frame; the head lies still
    on the bench), and pose head boxes centred on the lifter's torso, hips and thighs ("keep")
    are dropped, so the blur never hides a lifted buttock or the bar on the chest. Everyone
    else in the frame (spotters, background) still goes through pose.
    """
    out = {}
    if path.exists():
        for r in csv.DictReader(open(path, encoding="utf-8")):
            out.setdefault(r["video"], {"head": [], "keep": []})[r["kind"]].append(
                tuple(float(r[k]) for k in ("x1", "y1", "x2", "y2")))
    return out


def camera_shift(frames: list) -> np.ndarray:
    """Per-frame (dx, dy) camera translation in pixels relative to the first frame (phase
    correlation; hand-held clips drift by up to ~5 % of the frame). Manual regions follow it."""
    H, W = frames[0].shape[:2]
    S = 256
    win = cv2.createHanningWindow((S, S), cv2.CV_32F)
    g = lambda fr: cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32)
    ref = g(frames[0])
    out = np.zeros((len(frames), 2))
    for i, fr in enumerate(frames[1:], 1):
        (dx, dy), _ = cv2.phaseCorrelate(ref, g(fr), win)
        out[i] = dx * W / S, dy * H / S
    return out


def place(box, shift, W, H):
    """Region in fractions of the first frame -> pixel box in a frame shifted by `shift`."""
    x1, y1, x2, y2 = box
    return (x1 * W + shift[0], y1 * H + shift[1], x2 * W + shift[0], y2 * H + shift[1])


def head_boxes(kps: np.ndarray, boxes: np.ndarray) -> list:
    """Head boxes (x1, y1, x2, y2) of all persons in one frame.

    kps: (n, 17, 3) keypoints (x, y, conf); boxes: (n, 4) person boxes xyxy.
    Boxes are larger than the head itself so they also cover hair.
    """
    out = []
    for kp, b in zip(kps, boxes):
        h = kp[HEAD_KP]
        m = h[:, 2] >= MIN_HEAD_CONF
        bw, bh = b[2] - b[0], b[3] - b[1]
        sh, hp = kp[[L_SHOULDER, R_SHOULDER]], kp[[L_HIP, R_HIP]]
        shoulders = sh[sh[:, 2] > MIN_BODY_CONF, :2].mean(0) if (sh[:, 2] > MIN_BODY_CONF).any() else None
        hips = hp[hp[:, 2] > MIN_BODY_CONF, :2].mean(0) if (hp[:, 2] > MIN_BODY_CONF).any() else None
        torso = float(np.linalg.norm(shoulders - hips)) if shoulders is not None and hips is not None else 0.0
        # The torso is trustworthy unless foreshortened to a point (bench filmed from the feet)
        torso_ok = torso >= 0.2 * max(bw, bh)
        pb = []
        if m.any():
            c = h[m, :2].mean(0)
            # With a trustworthy torso, reject head keypoints closer to the hips than to the
            # shoulders (an occluded head gets "drawn" on a belly or knee). Without one, blur
            # anyway: on the bench filmed from the feet a missed face is the bigger risk.
            plausible = not torso_ok or np.linalg.norm(c - shoulders) <= np.linalg.norm(c - hips)
            if plausible:
                spread = np.ptp(h[m, :2], axis=0).max() if m.sum() > 1 else 0
                s = max(2.6 * spread, 0.6 * torso, 0.13 * max(bw, bh), 16)
                pb.append((c[0] - s / 2, c[1] - 0.6 * s, c[0] + s / 2, c[1] + 0.5 * s))
        if torso_ok:
            # Only with a trustworthy torso: on a bench filmed from the feet the model puts
            # shoulders and hips almost on one point and the box would land on the chest
            c = shoulders + 0.4 * (shoulders - hips)
            s = 0.75 * torso
            pb.append((c[0] - s / 2, c[1] - s / 2, c[0] + s / 2, c[1] + s / 2))
        if not pb and not m.any() and bh >= 1.3 * bw:
            # Head not recognised (person cut off by the frame edge): top of an upright person box
            c = np.array([(b[0] + b[2]) / 2, b[1] + 0.09 * bh])
            s = max(0.3 * bw, 0.16 * bh)
            pb.append((c[0] - s / 2, c[1] - 0.6 * s, c[0] + s / 2, c[1] + 0.5 * s))
        out += pb
    return out


def blur_boxes(fr: np.ndarray, boxes) -> np.ndarray:
    """Irreversibly blur elliptical regions (mosaic, then strong Gaussian), feathered edges."""
    H, W = fr.shape[:2]
    for (x1, y1, x2, y2) in boxes:
        x1, y1 = int(max(0, np.floor(x1))), int(max(0, np.floor(y1)))
        x2, y2 = int(min(W, np.ceil(x2))), int(min(H, np.ceil(y2)))
        if x2 - x1 < 4 or y2 - y1 < 4:
            continue
        roi = fr[y1:y2, x1:x2]
        small = cv2.resize(roi, (max(1, (x2 - x1) // 10), max(1, (y2 - y1) // 10)), interpolation=cv2.INTER_AREA)
        mos = cv2.resize(small, (x2 - x1, y2 - y1), interpolation=cv2.INTER_LINEAR)
        k = max(3, (min(x2 - x1, y2 - y1) // 3) | 1)
        blur = cv2.GaussianBlur(mos, (k, k), 0)
        mask = np.zeros((y2 - y1, x2 - x1), np.uint8)
        cv2.ellipse(mask, ((x2 - x1) // 2, (y2 - y1) // 2), ((x2 - x1) // 2, (y2 - y1) // 2), 0, 0, 360, 255, -1)
        mask = cv2.GaussianBlur(mask, (0, 0), max(1, (x2 - x1) / 25))[..., None] / 255.0
        fr[y1:y2, x1:x2] = (blur * mask + roi * (1 - mask)).astype(np.uint8)
    return fr


def draw_boxes(fr: np.ndarray, boxes, color=(0, 255, 0)) -> np.ndarray:
    """Debug view: box outlines instead of blur."""
    for (x1, y1, x2, y2) in boxes:
        cv2.rectangle(fr, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
    return fr


def load_model(path: str):
    from ultralytics import YOLO
    p = Path(path) if path else Path(__file__).with_name("yolo11s-pose.pt")
    if not p.exists():
        sys.exit(f"pose weights not found: {p} (pass --model)")
    return YOLO(str(p))


def read_frames(path: Path) -> list:
    cap = cv2.VideoCapture(str(path))
    frames = []
    while True:
        ok, fr = cap.read()
        if not ok:
            break
        frames.append(fr)
    cap.release()
    if not frames:
        raise RuntimeError(f"cannot read {path}")
    return frames


def anonymize_video(model, src: Path, dst: Path, imgsz: int, hold: int, regions=None, debug: bool = False) -> dict:
    """Blur all heads in src, write dst in the dataset standard; return per-clip stats."""
    frames = read_frames(src)
    H, W = frames[0].shape[:2]
    regions = regions or {"head": [], "keep": []}
    shift = camera_shift(frames) if regions["head"] or regions["keep"] else np.zeros((len(frames), 2))
    per_frame, fixed, persons, dropped = [], [], [], 0
    for i, fr in enumerate(frames):
        fixed.append([place(b, shift[i], W, H) for b in regions["head"]])
        keep = [place(b, shift[i], W, H) for b in regions["keep"]]
        r = model.predict(fr, imgsz=imgsz, conf=PERSON_CONF, verbose=False)[0]
        if r.boxes is None or not len(r.boxes):
            per_frame.append([])
            persons.append(0)
            continue
        hb = head_boxes(r.keypoints.data.cpu().numpy(), r.boxes.xyxy.cpu().numpy())
        inside = lambda b: any(k[0] <= (b[0] + b[2]) / 2 <= k[2] and k[1] <= (b[1] + b[3]) / 2 <= k[3] for k in keep)
        dropped += sum(inside(b) for b in hb)
        per_frame.append([b for b in hb if not inside(b)])
        persons.append(len(r.boxes))
    W2, H2 = W - W % 2, H - H % 2
    tmp = dst.with_name(dst.stem + ".tmp" + dst.suffix)
    dst.parent.mkdir(parents=True, exist_ok=True)
    enc = subprocess.Popen(
        ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{W2}x{H2}",
         "-r", str(FPS), "-i", "-", "-an", "-c:v", "libx264", "-preset", "medium", "-crf", str(CRF),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(tmp)], stdin=subprocess.PIPE)
    n = len(frames)
    for i, fr in enumerate(frames):
        if debug:
            fr = draw_boxes(fr, per_frame[i])
            fr = draw_boxes(fr, fixed[i], (0, 0, 255))
            fr = draw_boxes(fr, [place(b, shift[i], W, H) for b in regions["keep"]], (255, 0, 0))
        else:
            near = [b for j in range(max(0, i - hold), min(n, i + hold + 1)) for b in per_frame[j]]
            fr = blur_boxes(fr, near + fixed[i])
        enc.stdin.write(np.ascontiguousarray(fr[:H2, :W2]).tobytes())
    enc.stdin.close()
    if enc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed for {dst}")
    tmp.replace(dst)
    # Frames whose own detection found no head and no neighbour within the hold covered for it
    own = np.array([len(b) > 0 or len(f) > 0 for b, f in zip(per_frame, fixed)])
    covered = np.array([own[max(0, i - hold):i + hold + 1].any() for i in range(n)])
    return {"video": src.name, "frames": n, "width": W2, "height": H2,
            "manual_head": len(regions["head"]), "pose_boxes_dropped": dropped,
            "max_shift_px": round(float(np.abs(shift).max()), 1),
            "max_persons": max(persons), "frames_no_person": int(sum(p == 0 for p in persons)),
            "frames_no_head_box": int((~own).sum()), "frames_uncovered": int((~covered).sum()),
            "uncovered_idx": " ".join(str(i) for i in np.flatnonzero(~covered)[:50])}


def cmd_videos(a):
    src, dst = Path(a.src), Path(a.dst)
    if src.resolve() == dst.resolve():
        sys.exit("src and dst must differ: keep the unblurred originals")
    videos = sorted(src.glob("*.mp4"))
    if a.only:
        want = set(a.only.split(","))
        videos = [v for v in videos if v.name in want]
    k, n = map(int, a.part.split("/"))
    videos = videos[k::n]
    model = load_model(a.model)
    regions = load_regions()
    report = Path(a.report) if a.report else src / (f"anonymize_report_{k}of{n}.csv" if n > 1 else "anonymize_report.csv")
    rows, t0 = [], time.time()
    for j, v in enumerate(videos):
        t = time.time()
        r = anonymize_video(model, v, dst / v.name, a.imgsz, HOLD, regions.get(v.name), a.debug)
        rows.append(r)
        print(f"[{k}/{n}] {j + 1}/{len(videos)} {v.name}: {r['frames']} fr, up to {r['max_persons']} persons, "
              f"{r['frames_uncovered']} uncovered, {time.time() - t:.1f} s", flush=True)
        with open(report, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    print(f"[{k}/{n}] done in {(time.time() - t0) / 60:.1f} min, report: {report}", flush=True)


def cmd_figure(a):
    """Rebuild a figure or still made of square clip frames from the blurred clips.

    The image is a grid of square tiles (side --tile, --gap pixels apart). Each tile is matched
    to the most similar frame of the listed original clips and replaced by the same frame of
    the blurred clip, so figures carry exactly the blur of the released data.
    """
    img = cv2.imread(a.src)
    if img is None:
        sys.exit(f"cannot read {a.src}")
    T, G = a.tile, a.gap
    H, W = img.shape[:2]
    cols, rows = (W + G) // (T + G), (H + G) // (T + G)
    if cols * (T + G) - G != W or rows * (T + G) - G != H:
        sys.exit(f"{W}x{H} is not a grid of {T}px tiles with {G}px gaps")
    small = lambda fr: cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
    cand = []  # (clip, frame index, thumbnail)
    for c in a.clips.split(","):
        for i, fr in enumerate(read_frames(Path(a.orig) / f"{c}.mp4")):
            cand.append((c, i, small(fr)))
    blurred = {}
    for r in range(rows):
        for c in range(cols):
            y, x = r * (T + G), c * (T + G)
            t = small(img[y:y + T, x:x + T])
            clip, i, err = min(((cl, i, float(np.mean((th - t) ** 2))) for cl, i, th in cand), key=lambda z: z[2])
            if clip not in blurred:
                blurred[clip] = read_frames(Path(a.blurred) / f"{clip}.mp4")
            fr = blurred[clip][i]
            img[y:y + T, x:x + T] = cv2.resize(fr, (T, T), interpolation=cv2.INTER_AREA)
            flag = "" if err < 60 else "  <- poor match, check this tile"
            print(f"tile r{r}c{c}: {clip} frame {i} (mse {err:.1f}){flag}")
    cv2.imwrite(a.dst, img, [cv2.IMWRITE_JPEG_QUALITY, a.quality])
    print(f"{a.src} -> {a.dst}")


def cmd_regions(a):
    """Sheets of the original clips with the manual regions drawn (red: head, always blurred;
    blue: keep, pose boxes there are dropped), for checking anonymize_regions.csv."""
    regions = load_regions()
    vids = sorted(regions)
    if a.only:
        vids = [v for v in vids if v in set(a.only.split(","))]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in vids:
        frames = read_frames(Path(a.src) / v)
        H, W = frames[0].shape[:2]
        shift = camera_shift(frames)
        tiles = []
        for i in np.linspace(0, len(frames) - 1, a.per_clip).astype(int):
            fr = frames[i].copy()
            draw_boxes(fr, [place(b, shift[i], W, H) for b in regions[v]["head"]], (0, 0, 255))
            draw_boxes(fr, [place(b, shift[i], W, H) for b in regions[v]["keep"]], (255, 0, 0))
            tiles.append(np.pad(cv2.resize(fr, (a.size, a.size), interpolation=cv2.INTER_AREA), ((0, 4), (0, 4), (0, 0))))
        row = np.hstack(tiles)
        cv2.putText(row, v[:-4], (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(row)
    for k in range(0, len(rows), a.per_sheet):
        cv2.imwrite(str(out / f"regions_{k // a.per_sheet + 1:02d}.jpg"), np.vstack(rows[k:k + a.per_sheet]),
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{(len(rows) + a.per_sheet - 1) // a.per_sheet} sheet(s) in {out}")


def cmd_review(a):
    """Contact sheets of the blurred clips: frames at fixed points of each clip plus, from the
    report, frames no head box covered (red frame). A person reviews them for any visible face."""
    vids = sorted(v for v in Path(a.dir).glob("*.mp4") if ".tmp" not in v.name)
    if a.only:
        want = set(a.only.split(","))
        vids = [v for v in vids if v.name in want]
    risky = {}
    if a.report:
        for rep in Path(a.report).parent.glob(Path(a.report).name):
            for r in csv.DictReader(open(rep, encoding="utf-8")):
                risky[r["video"]] = [int(x) for x in r["uncovered_idx"].split()]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for v in vids:
        cap = cv2.VideoCapture(str(v))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        idx = [int(n * p) for p in np.linspace(0.05, 0.95, a.per_clip)]
        extra = risky.get(v.name, [])
        idx += extra[:: max(1, len(extra) // 2)][:2]
        tiles = []
        for i in idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, min(i, n - 1))
            ok, fr = cap.read()
            if not ok:
                fr = np.zeros((a.size, a.size, 3), np.uint8)
            fr = cv2.resize(fr, (a.size, int(fr.shape[0] * a.size / fr.shape[1])), interpolation=cv2.INTER_AREA)
            if i in extra:
                cv2.rectangle(fr, (0, 0), (fr.shape[1] - 1, fr.shape[0] - 1), (0, 0, 255), 3)
            tiles.append(fr)
        cap.release()
        h = max(t.shape[0] for t in tiles)
        row = np.hstack([np.pad(t, ((0, h - t.shape[0]), (0, 4), (0, 0))) for t in tiles])
        cv2.putText(row, v.stem, (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
        rows.append(row)
    Wmax = max(r.shape[1] for r in rows)
    for k in range(0, len(rows), a.per_sheet):
        part = [np.pad(r, ((0, 6), (0, Wmax - r.shape[1]), (0, 0))) for r in rows[k:k + a.per_sheet]]
        cv2.imwrite(str(out / f"review_{k // a.per_sheet + 1:02d}.jpg"), np.vstack(part), [cv2.IMWRITE_JPEG_QUALITY, 85])
    print(f"{(len(rows) + a.per_sheet - 1) // a.per_sheet} sheet(s) in {out}; red frame = frame no head box covered")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("videos", help="blur all clips in a folder")
    v.add_argument("src")
    v.add_argument("dst")
    v.add_argument("--only", default="", help="comma-separated file names")
    v.add_argument("--part", default="0/1", help="k/n: every n-th clip starting at k (parallel workers)")
    v.add_argument("--report", default="", help="CSV with per-clip stats (default: in src)")
    v.add_argument("--imgsz", type=int, default=960)
    v.add_argument("--debug", action="store_true", help="draw head boxes instead of blurring")
    v.add_argument("--model", default="")
    f = sub.add_parser("figure", help="rebuild a figure of clip frames from the blurred clips")
    f.add_argument("src", help="original figure (unblurred)")
    f.add_argument("dst")
    f.add_argument("--clips", required=True, help="comma-separated clip names without .mp4")
    f.add_argument("--tile", type=int, required=True, help="tile side in pixels")
    f.add_argument("--gap", type=int, default=0, help="pixels between tiles")
    f.add_argument("--orig", default="data_unblurred", help="folder with the original clips")
    f.add_argument("--blurred", default="data", help="folder with the blurred clips")
    f.add_argument("--quality", type=int, default=92)
    g = sub.add_parser("regions", help="draw the manual regions on the original clips")
    g.add_argument("src", help="folder with the original clips")
    g.add_argument("out")
    g.add_argument("--only", default="", help="comma-separated file names")
    g.add_argument("--per-clip", type=int, default=5)
    g.add_argument("--per-sheet", type=int, default=5)
    g.add_argument("--size", type=int, default=260)
    r = sub.add_parser("review", help="contact sheets for a manual check")
    r.add_argument("dir")
    r.add_argument("out")
    r.add_argument("--report", default="", help="report CSV (glob allowed, e.g. anonymize_report*.csv)")
    r.add_argument("--only", default="", help="comma-separated file names")
    r.add_argument("--per-clip", type=int, default=6)
    r.add_argument("--per-sheet", type=int, default=8)
    r.add_argument("--size", type=int, default=240)
    a = ap.parse_args()
    {"videos": cmd_videos, "figure": cmd_figure, "regions": cmd_regions, "review": cmd_review}[a.cmd](a)


if __name__ == "__main__":
    main()
