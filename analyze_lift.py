#!/usr/bin/env python3
"""Analiza powerlifting videa pomocu Gemma 4 E2B (gemma4:e2b) preko Ollame.

Skripta uzorkuje frameove iz videa, prosljedjuje ih multimodalnom modelu i
vraca koja je vjezba prikazana te je li izvedena s ispravnom tehnikom.

Preduvjeti:
    1. Ollama instaliran i pokrenut, model povucen:  ollama pull gemma4:e2b
    2. pip install ollama opencv-python

Primjer:
    python analyze_lift.py squat.mp4
    python analyze_lift.py deadlift.mp4 --fps 2 --max-frames 10 --json
"""

import argparse
import json
import sys

import cv2
import ollama

DEFAULT_MODEL = "gemma4:e4b"


def extract_frames(video_path: str, fps: float, max_frames: int) -> list[bytes]:
    """Uzorkuje frameove iz videa i vraca ih kao listu JPEG bytes.

    Frameovi se biraju ravnomjerno kroz cijelo trajanje videa (do max_frames)
    kako bi pokrili cijeli pokret, a ne samo pocetak.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Ne mogu otvoriti video: {video_path}")

    video_fps = cap.get(cv2.CAP_PROP_FPS) or 0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    if total_frames <= 0:
        # Neki kontejneri ne prijave broj frameova - procitaj sve rucno.
        total_frames = _count_frames(cap)
        cap.release()
        cap = cv2.VideoCapture(video_path)

    if total_frames <= 0:
        cap.release()
        raise RuntimeError(f"Video nema citljivih frameova: {video_path}")

    # Koliko frameova bismo uzeli na zadanoj stopi uzorkovanja...
    if video_fps > 0:
        duration_s = total_frames / video_fps
        wanted = max(1, int(duration_s * fps))
    else:
        wanted = max_frames

    # ...ali nikad vise od max_frames.
    wanted = min(wanted, max_frames, total_frames)

    # Ravnomjerno rasporedjeni indeksi frameova kroz cijeli video.
    if wanted == 1:
        indices = [total_frames // 2]
    else:
        step = (total_frames - 1) / (wanted - 1)
        indices = [round(i * step) for i in range(wanted)]

    frames: list[bytes] = []
    for idx in indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        ok, buf = cv2.imencode(".jpg", frame)
        if ok:
            frames.append(buf.tobytes())

    cap.release()

    if not frames:
        raise RuntimeError(f"Nije izvucen nijedan frame iz: {video_path}")

    return frames


def _count_frames(cap: "cv2.VideoCapture") -> int:
    """Fallback brojanje frameova kad metapodaci nisu pouzdani."""
    count = 0
    while True:
        ok = cap.grab()
        if not ok:
            break
        count += 1
    return count


def build_prompt() -> str:
    """Prompt koji modelu zadaje ulogu suca za powerlifting i trazi JSON izlaz."""
    return (
        "Ti si iskusni sudac i trener za powerlifting. Prilozene slike su "
        "sekvencijalni frameovi (kronoloskim redom) JEDNOG ponavljanja vjezbe. "
        "Analiziraj ih kao cjelinu.\n\n"
        "Zadatak:\n"
        "1. Odredi koja je vjezba prikazana (squat / bench press / deadlift / "
        "ostalo).\n"
        "2. Procijeni je li tehnika ispravna i navedi konkretne probleme ako "
        "postoje (npr. dubina cucnja, zaobljena ledja, gubitak ravnoteze, "
        "lakat polozaj, nejednak hvat, butt rise itd.).\n\n"
        "Odgovori ISKLJUCIVO validnim JSON objektom, bez teksta oko njega, "
        "tocno s ovim poljima:\n"
        "{\n"
        '  "exercise": "<naziv vjezbe>",\n'
        '  "confidence": <broj 0.0-1.0>,\n'
        '  "form_correct": <true ili false>,\n'
        '  "form_issues": ["<problem 1>", "<problem 2>"],\n'
        '  "notes": "<kratak komentar>"\n'
        "}"
    )


def analyze(frames: list[bytes], model: str, prompt: str) -> dict:
    """Salje frameove modelu i vraca parsirani rezultat kao dict."""
    response = ollama.chat(
        model=model,
        messages=[{"role": "user", "content": prompt, "images": frames}],
        options={"temperature": 0.2},
    )
    content = response["message"]["content"]
    return _parse_result(content)


def _parse_result(content: str) -> dict:
    """Robusno izvlaci JSON iz odgovora modela; fallback na sirovi tekst."""
    text = content.strip()

    # Skini eventualne markdown ograde (```json ... ```).
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.lstrip().lower().startswith("json"):
            text = text.lstrip()[4:]

    # Pokusaj direktno, pa izolacijom prvog { ... } bloka.
    for candidate in (text, _extract_json_block(text)):
        if candidate is None:
            continue
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    return {"raw_response": content.strip()}


def _extract_json_block(text: str) -> str | None:
    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return text[start : end + 1]
    return None


def format_result(result: dict) -> str:
    """Ljudski citljiv ispis rezultata."""
    if "raw_response" in result:
        return (
            "Model nije vratio strukturirani JSON. Sirovi odgovor:\n\n"
            + result["raw_response"]
        )

    lines = []
    exercise = result.get("exercise", "nepoznato")
    conf = result.get("confidence")
    conf_str = f" (pouzdanost {conf:.0%})" if isinstance(conf, (int, float)) else ""
    lines.append(f"Vjezba: {exercise}{conf_str}")

    form_ok = result.get("form_correct")
    if form_ok is True:
        lines.append("Tehnika: ISPRAVNA")
    elif form_ok is False:
        lines.append("Tehnika: PROBLEMATICNA")
    else:
        lines.append("Tehnika: nije procijenjeno")

    issues = result.get("form_issues") or []
    if issues:
        lines.append("Problemi:")
        for issue in issues:
            lines.append(f"  - {issue}")

    notes = result.get("notes")
    if notes:
        lines.append(f"Napomena: {notes}")

    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Analiza powerlifting videa pomocu Gemma 4 E2B (Ollama)."
    )
    parser.add_argument("video", help="Putanja do video datoteke")
    parser.add_argument(
        "--fps",
        type=float,
        default=1.0,
        help="Koliko frameova/sek uzorkovati (default: 1.0)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=8,
        help="Maksimalan broj slika poslanih modelu (default: 8)",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help=f"Naziv Ollama modela (default: {DEFAULT_MODEL})",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Ispisi cisti JSON umjesto formatiranog teksta",
    )
    args = parser.parse_args(argv)

    try:
        frames = extract_frames(args.video, args.fps, args.max_frames)
    except (RuntimeError, FileNotFoundError) as e:
        print(f"Greska pri citanju videa: {e}", file=sys.stderr)
        return 1

    if not args.json:
        print(f"Izvuceno {len(frames)} frameova, saljem modelu '{args.model}'...",
              file=sys.stderr)

    try:
        result = analyze(frames, args.model, build_prompt())
    except ollama.ResponseError as e:
        print(
            f"Ollama greska: {e}\n"
            f"Provjeri da je model povucen: ollama pull {args.model}",
            file=sys.stderr,
        )
        return 2
    except ConnectionError:
        print(
            "Ne mogu se spojiti na Ollamu. Je li servis pokrenut? (ollama serve)",
            file=sys.stderr,
        )
        return 2

    if args.json:
        print(json.dumps(result, ensure_ascii=False, indent=2))
    else:
        print(format_result(result))

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
