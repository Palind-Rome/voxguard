"""Plan or generate modern TTS trials through Azure Speech, or import other engines.

Azure REST reference:
https://learn.microsoft.com/en-us/azure/ai-services/speech-service/rest-text-to-speech
Credentials are read from AZURE_SPEECH_KEY and AZURE_SPEECH_REGION.
"""

import argparse
import csv
import io
import json
import os
import re
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from xml.sax.saxutils import escape, quoteattr

import soundfile as sf
import torch

from experiments.evaluate import file_sha256
from voxguard.data import load_audio

FIELDS = ["file", "label", "generator", "voice", "region", "text", "status", "sha256", "source", "created_utc"]
TEXTS = [
    "Please transfer fifty dollars to the savings account before Friday afternoon.",
    "The appointment has moved to Tuesday morning at half past nine.",
    "Your package will arrive on the fifteenth of December at the front desk.",
    "The final payment is three hundred dollars and includes the delivery fee.",
    "Our meeting starts at ten tomorrow, so please arrive a few minutes early.",
    "The train leaves from platform six, and the journey takes forty minutes.",
    "I have checked the invoice and confirmed that the account details are correct.",
    "Please call me after lunch so that we can discuss the revised project schedule.",
    "The classroom will be available until six, and the recording equipment is ready.",
    "We received your application yesterday and will send a reply within two weeks.",
    "The hotel reservation is for three nights, beginning on Monday the seventh.",
    "Please bring the signed document and a copy of the receipt to our office.",
    "The customer requested a refund of eighty dollars for the cancelled service.",
    "Our group will present the final project on Wednesday at two in the afternoon.",
    "The access code expires at midnight, so please complete the registration today.",
    "The replacement part costs twenty dollars and should arrive later this week.",
    "I left the blue folder beside the computer in the second floor meeting room.",
    "The revised budget includes travel, equipment, accommodation, and printing costs.",
    "Please confirm the date and the amount before you approve the bank transfer.",
    "The technician tested the microphone twice and saved both recordings for review.",
]
VOICES = ["en-US-JennyNeural", "en-US-GuyNeural", "en-US-AriaNeural"]


def write_manifest(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(path)


def make_plan(path):
    rows = [{"file": f"azure_{voice_index*len(TEXTS)+i+1:03d}.wav", "label": "spoof",
             "generator": "azure_tts", "voice": voice, "text": text, "status": "pending",
             "sha256": "", "source": "Microsoft Azure Speech neural TTS", "created_utc": ""}
            for voice_index, voice in enumerate(VOICES) for i, text in enumerate(TEXTS)]
    if Path(path).exists():
        raise FileExistsError("Manifest already exists; preserve generation records or choose a new path.")
    write_manifest(path, rows)
    return rows


def azure_synthesize(text, voice, *, key, region):
    if not key or not re.fullmatch(r"[a-z0-9-]+", region or ""):
        raise ValueError("Set AZURE_SPEECH_KEY and a valid AZURE_SPEECH_REGION.")
    locale = "-".join(voice.split("-")[:2])
    ssml = (f'<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" '
            f'xml:lang={quoteattr(locale)}><voice name={quoteattr(voice)}>'
            f'{escape(text)}</voice></speak>')
    request = urllib.request.Request(
        f"https://{region}.tts.speech.microsoft.com/cognitiveservices/v1",
        data=ssml.encode("utf-8"), method="POST", headers={
            "Ocp-Apim-Subscription-Key": key, "Content-Type": "application/ssml+xml",
            "X-Microsoft-OutputFormat": "riff-16khz-16bit-mono-pcm", "User-Agent": "VoxGuard"})
    try:
        with urllib.request.urlopen(request, timeout=45) as response:
            content = response.read()
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"Azure Speech returned HTTP {exc.code}; check region, voice and quota.") from None
    waveform, sample_rate = sf.read(io.BytesIO(content), dtype="float32")
    if sample_rate != 16000 or waveform.ndim != 1 or not len(waveform):
        raise ValueError("Azure returned an unexpected format; expected 16 kHz mono WAV.")
    return torch.from_numpy(waveform)


def generate(manifest, output_dir, *, provider="azure", source_dir=None, limit=None, dry_run=False):
    with Path(manifest).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    if not rows:
        raise ValueError("The generation manifest is empty.")
    root = Path(output_dir).resolve()
    selected = []
    for row in rows:
        path = (root / row["file"]).resolve()
        if not path.is_relative_to(root) or Path(row["file"]).suffix.lower() != ".wav":
            raise ValueError("Manifest files must be relative WAV paths inside the output directory.")
        if provider == "azure" and row["generator"] != "azure_tts":
            continue
        if provider == "import" and row["generator"] not in {"cosyvoice", "gpt_sovits"}:
            continue
        if row["status"] == "ready":
            if not path.is_file() or file_sha256(path) != row["sha256"]:
                raise ValueError(f"Previously generated audio is missing or changed: {row['file']}")
            continue
        selected.append(row)
    if limit is not None:
        if limit < 1:
            raise ValueError("Limit must be positive.")
        selected = selected[:limit]
    plan = {"pending_trials": len(selected), "text_characters": sum(len(r["text"]) for r in selected),
            "provider": provider, "dry_run": dry_run}
    if dry_run:
        return plan
    if provider == "import" and source_dir is None:
        raise ValueError("--source-dir is required when importing CosyVoice/GPT-SoVITS outputs.")
    key, region = os.getenv("AZURE_SPEECH_KEY"), os.getenv("AZURE_SPEECH_REGION")
    for row in selected:
        if provider == "azure":
            waveform = azure_synthesize(row["text"], row["voice"], key=key, region=region)
        elif provider == "import":
            if row["generator"] not in {"cosyvoice", "gpt_sovits"} or not row["source"]:
                raise ValueError("Imported trials require cosyvoice/gpt_sovits and source provenance.")
            source = (Path(source_dir).resolve() / row["file"]).resolve()
            if not source.is_relative_to(Path(source_dir).resolve()):
                raise ValueError("Imported source escapes its root.")
            waveform, _ = load_audio(source)
        else:
            raise ValueError("Provider must be azure or import.")
        path = root / row["file"]
        path.parent.mkdir(parents=True, exist_ok=True)
        sf.write(path, waveform.numpy(), 16000, subtype="PCM_16")
        row.update(status="ready", sha256=file_sha256(path),
                   created_utc=datetime.now(timezone.utc).isoformat())
        if provider == "azure":
            row["region"] = region
        write_manifest(manifest, rows)
        print(f"Generated and verified {row['file']}", flush=True)
    return plan


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", default="experiments/datasets/modern_tts_manifest.csv")
    parser.add_argument("--output-dir", default="data/modern_tts")
    parser.add_argument("--make-plan", action="store_true", help="Create a 60-trial pending Azure plan.")
    parser.add_argument("--provider", choices=["azure", "import"], default="azure")
    parser.add_argument("--source-dir")
    parser.add_argument("--limit", type=int, help="Generate only this many pending trials.")
    parser.add_argument("--dry-run", action="store_true", help="Count requests/characters without API calls.")
    args = parser.parse_args()
    if args.make_plan:
        make_plan(args.manifest)
    else:
        print(json.dumps(generate(args.manifest, args.output_dir, provider=args.provider,
                                   source_dir=args.source_dir, limit=args.limit, dry_run=args.dry_run)))


if __name__ == "__main__":
    main()
