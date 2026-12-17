import base64
import gc
import json
import os
import re
import subprocess
import tempfile
import traceback
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import runpod
import soundfile as sf
import torch
from faster_whisper import WhisperModel
from parler_tts import ParlerTTSForConditionalGeneration
from sklearn.cluster import AgglomerativeClustering
from speechbrain.inference.speaker import EncoderClassifier
from transformers import AutoTokenizer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODELS = {}

OPENROUTER_API_KEY = os.environ.get("OPENROUTER_API_KEY", "")
OPENROUTER_MODEL = os.environ.get("OPENROUTER_MODEL", "google/gemini-3.8-flash")
PARLER_MODEL_ID = "naklitechie/indic-parler-tts"

FEMALE_TAMIL_DESCRIPTIONS = [
    "Jaya delivers a very expressive and animated speech with a natural conversational rhythm and moderate speed. The recording is of very high quality, with the speaker's voice sounding clear and very close up.",
    "Kavitha delivers an expressive and animated speech with a lively conversational tone and moderate speed. The recording is of very high quality, with the speaker's voice sounding clear and very close up.",
]
MALE_TAMIL_DESCRIPTIONS = [
    "A male speaker delivers a very expressive and animated speech with a natural conversational rhythm and moderate speed. The recording is of very high quality, with the speaker's voice sounding clear and very close up.",
    "A male speaker with a slightly deeper voice delivers an expressive and animated speech with a lively conversational tone and moderate speed. The recording is of very high quality, with the speaker's voice sounding clear and very close up.",
]

SYSTEM_PROMPT = """You are an English-to-Tamil movie dialogue translator.
Translate the given numbered English movie lines into natural, conversational spoken Tamil (கொடுந்தமிழ்) that sounds like real people talking in a movie, NOT formal news-anchor Tamil.
Rules:
- Avoid Tanglish where natural spoken Tamil exists; drop formal/dictionary suffixes (use 'பண்றேன்' not 'பண்ணுகிறேன்', 'வாடி' not 'வா').
- Match the exact tone, emotion, and colloquial street slang of the original line.
- Keep each Tamil line roughly the same spoken length as the English line.
- Respect speaker tags like (SPEAKER_00) so pronouns stay consistent, but do NOT include speaker tags in your output.
- Preserve natural punctuation (!, ?, .) only. Do NOT insert bracketed tags like [laughter], [sigh], or [gasp].
- Keep the exact [ID] numbers. Output ONLY one line per input in this exact format: [ID] Tamil translation
- Do NOT output JSON, markdown, or explanations."""

FUZZY_MAP = {
    "a": "a4@*", "e": "e3*", "i": "i1l!|*", "l": "l1i|", "o": "o0*",
    "s": "s5$", "b": "b8", "g": "g9q", "u": "u*v", "z": "z2",
}


def run_cmd(cmd):
    res = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"Command failed: {' '.join(cmd)}\n{res.stderr[-1000:]}")
    return res


def load_models():
    if MODELS.get("ready"):
        return

    print("[init] Loading faster-whisper large-v3...")
    MODELS["whisper"] = WhisperModel(
        "large-v3",
        device=DEVICE,
        compute_type="int8_float16" if DEVICE == "cuda" else "int8",
    )

    print("[init] Loading SpeechBrain ECAPA-TDNN speaker encoder...")
    MODELS["spk_enc"] = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="/tmp/models/ecapa",
        run_opts={"device": DEVICE},
    )

    print(f"[init] Loading {PARLER_MODEL_ID}...")
    parler_model = ParlerTTSForConditionalGeneration.from_pretrained(PARLER_MODEL_ID).to(DEVICE)
    parler_model.eval()
    MODELS["tts"] = parler_model
    MODELS["tts_tok"] = AutoTokenizer.from_pretrained(PARLER_MODEL_ID, use_fast=False, legacy=True)
    MODELS["tts_desc_tok"] = AutoTokenizer.from_pretrained(
        parler_model.config.text_encoder._name_or_path, use_fast=False, legacy=True
    )

    MODELS["ready"] = True
    print("[init] All models loaded.")


def separate_vocals(audio_wav: Path, work_dir: Path):
    out_dir = work_dir / "demucs_out"
    run_cmd([
        "python3", "-m", "demucs",
        "-n", "htdemucs",
        "--two-stems=vocals",
        "-d", DEVICE,
        "-o", str(out_dir),
        str(audio_wav),
    ])
    stem_dir = out_dir / "htdemucs" / audio_wav.stem
    return stem_dir / "vocals.wav", stem_dir / "no_vocals.wav"


def merge_short_segments(segments, max_gap=0.35, max_dur=8.0):
    if not segments:
        return []
    merged = [dict(segments[0])]
    for seg in segments[1:]:
        prev = merged[-1]
        gap = seg["start"] - prev["end"]
        combined_dur = seg["end"] - prev["start"]
        if (
            seg["speaker"] == prev["speaker"]
            and gap <= max_gap
            and combined_dur <= max_dur
        ):
            prev["end"] = seg["end"]
            prev["text"] = f"{prev['text']} {seg['text']}".strip()
        else:
            merged.append(dict(seg))
    for i, seg in enumerate(merged):
        seg["id"] = i
    return merged


def transcribe_and_diarize(vocals_wav: Path, work_dir: Path):
    segments_gen, _ = MODELS["whisper"].transcribe(
        str(vocals_wav),
        language="en",
        vad_filter=True,
        vad_parameters={"min_silence_duration_ms": 300},
    )
    segments = [
        {"id": i, "start": s.start, "end": s.end, "text": s.text.strip()}
        for i, s in enumerate(segments_gen)
        if s.text.strip()
    ]
    if not segments:
        return []

    wav_16k = work_dir / "vocals_16k.wav"
    run_cmd(["ffmpeg", "-y", "-i", str(vocals_wav), "-ac", "1", "-ar", "16000", str(wav_16k)])
    audio, sr = sf.read(str(wav_16k), dtype="float32")

    embeddings = []
    valid_indices = []
    for idx, seg in enumerate(segments):
        s_idx = max(0, int(seg["start"] * sr))
        e_idx = min(len(audio), int(seg["end"] * sr))
        clip = audio[s_idx:e_idx]
        if len(clip) < int(0.4 * sr):
            continue
        tensor = torch.from_numpy(clip).unsqueeze(0).to(DEVICE)
        with torch.no_grad():
            emb = MODELS["spk_enc"].encode_batch(tensor).squeeze().cpu().numpy()
        norm = np.linalg.norm(emb)
        if norm > 0:
            emb = emb / norm
        embeddings.append(emb)
        valid_indices.append(idx)

    if len(embeddings) >= 2:
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric="cosine",
            linkage="average",
            distance_threshold=0.65,
        )
        labels = clustering.fit_predict(np.vstack(embeddings))
        for idx, lbl in zip(valid_indices, labels):
            segments[idx]["speaker"] = f"SPEAKER_{lbl:02d}"
        for idx, seg in enumerate(segments):
            if "speaker" not in seg:
                seg["speaker"] = segments[max(0, idx - 1)].get("speaker", "SPEAKER_00")
    else:
        for seg in segments:
            seg["speaker"] = "SPEAKER_00"

    return merge_short_segments(segments)


def parse_replacements(raw: str):
    rules = []
    for pair in (raw or "").split(","):
        if "=" not in pair:
            continue
        left, right = pair.split("=", 1)
        froms = [s.strip() for s in left.split("|") if s.strip()]
        to = right.strip()
        if froms:
            rules.append((froms, to))
    return rules


def build_fuzzy_pattern(term: str) -> str:
    out = []
    for ch in term.lower():
        if ch in FUZZY_MAP:
            out.append(f"[{re.escape(FUZZY_MAP[ch])}]")
        elif ch.isspace():
            out.append(r"\s+")
        else:
            out.append(re.escape(ch))
    return "".join(out)


def apply_replacements(text: str, rules) -> str:
    jobs = [(f, to) for froms, to in rules for f in froms]
    jobs.sort(key=lambda x: len(x[0]), reverse=True)
    out = text
    for frm, to in jobs:
        pattern = r"(?<![A-Za-z0-9])" + build_fuzzy_pattern(frm) + r"(?![A-Za-z0-9])"
        out = re.sub(pattern, lambda _: to, out, flags=re.IGNORECASE)
    return out


def call_openrouter(dialogue: str, api_key: str, model: str) -> str:
    if not api_key:
        raise RuntimeError("Missing 'openrouter_api_key' in input or OPENROUTER_API_KEY env var.")

    payload = {
        "model": model,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": dialogue},
        ],
        "temperature": 0.45,
    }
    req = urllib.request.Request(
        "https://openrouter.ai/api/v1/chat/completions",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            "HTTP-Referer": "https://runpod.io",
            "X-Title": "Tamil Video Dubber",
            "User-Agent": "Mozilla/5.0",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        body = e.read().decode("utf-8", errors="replace")
        raise RuntimeError(f"OpenRouter HTTP {e.code} for model '{model}': {body}")

    if "error" in data:
        raise RuntimeError(f"OpenRouter error: {data['error']}")

    choice = data["choices"][0]
    content = (choice.get("message") or {}).get("content")
    if not content:
        raise RuntimeError(
            f"OpenRouter returned empty content (finish_reason={choice.get('finish_reason')}): {choice}"
        )
    return content.strip()


def translate_segments(segments, api_key: str, model: str, window_size=10):
    translated = {}
    fallback_count = 0
    last_raw = ""

    for start in range(0, len(segments), window_size):
        batch = segments[start : start + window_size]
        dialogue = "\n".join(
            f'[{s["id"]}] ({s["speaker"]}) {s["text"]}' for s in batch
        )
        raw = call_openrouter(dialogue, api_key, model)
        last_raw = raw

        for line in raw.splitlines():
            m = re.match(r"^\s*[\*\-]*\s*\[?(\d+)\]?[\.\:\)\*]*\s*(.+)$", line)
            if m:
                seg_id = int(m.group(1))
                text = re.sub(r"^[\(\[]SPEAKER_\d+[\)\]]\s*", "", m.group(2)).strip()
                if text:
                    translated[seg_id] = text

        for s in batch:
            if s["id"] not in translated or not translated[s["id"]]:
                print(f"[translate] Missed segment {s['id']}. RAW:\n{raw[:600]}")
                translated[s["id"]] = s["text"]
                fallback_count += 1

    print(f"[translate] Done: {len(segments) - fallback_count}/{len(segments)} translated.")
    if fallback_count == len(segments):
        raise RuntimeError(
            f"0/{len(segments)} segments translated. Model='{model}'. RAW:\n{last_raw[:1000]}"
        )

    for s in segments:
        s["tamil"] = translated[s["id"]]
    return segments


def estimate_pitch_hz(clip: np.ndarray, sr: int) -> float:
    if len(clip) < int(0.1 * sr):
        return 140.0
    frame_len = int(0.04 * sr)
    hop = int(0.02 * sr)
    min_lag = int(sr / 320)
    max_lag = int(sr / 75)
    pitches = []
    for start in range(0, len(clip) - frame_len, hop):
        frame = clip[start : start + frame_len]
        if float(np.sqrt(np.mean(frame ** 2))) < 0.015:
            continue
        frame = frame - np.mean(frame)
        corr = np.correlate(frame, frame, mode="full")[frame_len - 1 :]
        if corr[0] <= 0:
            continue
        search = corr[min_lag : min(max_lag, len(corr))]
        if len(search) == 0:
            continue
        peak_idx = int(np.argmax(search))
        if search[peak_idx] / corr[0] > 0.35:
            pitches.append(sr / float(min_lag + peak_idx))
    return float(np.median(pitches)) if pitches else 140.0


def assign_speaker_descriptions(segments, vocals_wav: Path):
    audio, sr = sf.read(str(vocals_wav), dtype="float32")
    if audio.ndim > 1:
        audio = audio.mean(axis=1)

    by_speaker = {}
    for s in segments:
        by_speaker.setdefault(s["speaker"], []).append(s)

    descriptions = {}
    f_idx = 0
    m_idx = 0
    for spk, segs in sorted(by_speaker.items()):
        clips = []
        for s in segs[:5]:
            a = max(0, int(s["start"] * sr))
            b = min(len(audio), int(s["end"] * sr))
            if b > a:
                clips.append(audio[a:b])
        sample = np.concatenate(clips) if clips else np.zeros(1, dtype="float32")
        pitch = estimate_pitch_hz(sample, sr)
        if pitch >= 165.0:
            descriptions[spk] = FEMALE_TAMIL_DESCRIPTIONS[f_idx % len(FEMALE_TAMIL_DESCRIPTIONS)]
            f_idx += 1
        else:
            descriptions[spk] = MALE_TAMIL_DESCRIPTIONS[m_idx % len(MALE_TAMIL_DESCRIPTIONS)]
            m_idx += 1
        print(f"[voice] {spk}: pitch={pitch:.1f}Hz -> {descriptions[spk][:45]}...")
    return descriptions


def generate_parler_wav(text: str, description: str):
    tts = MODELS["tts"]
    tok = MODELS["tts_tok"]
    desc_tok = MODELS["tts_desc_tok"]

    desc_inputs = desc_tok(description, return_tensors="pt").to(DEVICE)
    prompt_inputs = tok(text, return_tensors="pt").to(DEVICE)

    with torch.no_grad():
        generation = tts.generate(
            input_ids=desc_inputs.input_ids,
            attention_mask=desc_inputs.attention_mask,
            prompt_input_ids=prompt_inputs.input_ids,
            prompt_attention_mask=prompt_inputs.attention_mask,
            do_sample=True,
            temperature=0.95,
        )
    wav = generation.detach().cpu().numpy().squeeze().astype(np.float32)
    return wav, tts.config.sampling_rate


def synthesize_and_mix(segments, speaker_descs, vocals_wav: Path, no_vocals_wav: Path, work_dir: Path):
    bg, bg_sr = sf.read(str(no_vocals_wav), dtype="float32")
    if bg.ndim == 1:
        bg = np.stack([bg, bg], axis=-1)

    vocals_audio, vocals_sr = sf.read(str(vocals_wav), dtype="float32")
    if vocals_audio.ndim > 1:
        vocals_audio = vocals_audio.mean(axis=1)

    dub_track = np.zeros_like(bg, dtype="float32")

    for s in segments:
        text = re.sub(r"\[[^\]]+\]", "", s["tamil"] or "").strip()
        if not text:
            continue

        target_dur = max(0.3, s["end"] - s["start"])
        v_start = max(0, int(s["start"] * vocals_sr))
        v_end = min(len(vocals_audio), int(s["end"] * vocals_sr))
        orig_clip = vocals_audio[v_start:v_end]

        desc = speaker_descs[s["speaker"]]
        wav, tts_sr = generate_parler_wav(text, desc)
        actual_dur = len(wav) / float(tts_sr)

        seg_wav = work_dir / f"seg_{s['id']}.wav"
        sf.write(str(seg_wav), wav, tts_sr)

        resampled = work_dir / f"seg_{s['id']}_rs.wav"
        ff_cmd = ["ffmpeg", "-y", "-i", str(seg_wav)]
        if actual_dur > target_dur * 1.25:
            tempo = min(1.25, actual_dur / target_dur)
            ff_cmd += ["-filter:a", f"atempo={tempo:.3f}"]
        ff_cmd += ["-ac", "2", "-ar", str(bg_sr), str(resampled)]
        run_cmd(ff_cmd)

        print(f"[seg {s['id']}] {s['speaker']} | target={target_dur:.2f}s actual={actual_dur:.2f}s | text={text}")

        clip, _ = sf.read(str(resampled), dtype="float32")
        if clip.ndim == 1:
            clip = np.stack([clip, clip], axis=-1)

        if len(orig_clip) > 0:
            orig_rms = float(np.sqrt(np.mean(orig_clip ** 2)))
            dub_rms = float(np.sqrt(np.mean(clip ** 2)))
            if dub_rms > 1e-5 and orig_rms > 1e-5:
                gain = float(np.clip(orig_rms / dub_rms, 0.35, 1.6))
                clip = clip * gain

        start_sample = int(s["start"] * bg_sr)
        end_sample = min(len(dub_track), start_sample + len(clip))
        if end_sample > start_sample:
            dub_track[start_sample:end_sample] += clip[: end_sample - start_sample]

    mixed = np.clip(bg * 0.75 + dub_track * 1.15, -1.0, 1.0)
    mixed_wav = work_dir / "mixed.wav"
    sf.write(str(mixed_wav), mixed, bg_sr)
    return mixed_wav


def format_srt_time(seconds: float) -> str:
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def build_srt(segments) -> str:
    blocks = []
    for i, s in enumerate(segments, 1):
        blocks.append(
            f"{i}\n{format_srt_time(s['start'])} --> {format_srt_time(s['end'])}\n{s['tamil']}\n"
        )
    return "\n".join(blocks)


def handler(job):
    try:
        load_models()
        inp = job.get("input", {})
        video_b64 = inp.get("video_base64")
        if not video_b64:
            return {"error": "Missing 'video_base64' in input."}

        or_key = inp.get("openrouter_api_key") or OPENROUTER_API_KEY
        or_model = inp.get("openrouter_model") or OPENROUTER_MODEL
        replace_rules = parse_replacements(inp.get("replace_rules", ""))

        with tempfile.TemporaryDirectory() as tmp:
            work_dir = Path(tmp)
            in_mp4 = work_dir / "input.mp4"
            in_mp4.write_bytes(base64.b64decode(video_b64))

            audio_wav = work_dir / "audio.wav"
            run_cmd(["ffmpeg", "-y", "-i", str(in_mp4), "-vn", "-acodec", "pcm_s16le", "-ar", "44100", "-ac", "2", str(audio_wav)])

            vocals_wav, no_vocals_wav = separate_vocals(audio_wav, work_dir)
            segments = transcribe_and_diarize(vocals_wav, work_dir)
            if not segments:
                return {"error": "No speech detected in video."}

            if replace_rules:
                for s in segments:
                    s["text"] = apply_replacements(s["text"], replace_rules)

            segments = translate_segments(segments, api_key=or_key, model=or_model, window_size=10)
            speaker_descs = assign_speaker_descriptions(segments, vocals_wav)
            mixed_wav = synthesize_and_mix(segments, speaker_descs, vocals_wav, no_vocals_wav, work_dir)

            out_mp4 = work_dir / "output_tamil.mp4"
            run_cmd([
                "ffmpeg", "-y",
                "-i", str(in_mp4),
                "-i", str(mixed_wav),
                "-c:v", "copy",
                "-map", "0:v:0",
                "-map", "1:a:0",
                "-c:a", "aac",
                "-b:a", "128k",
                "-shortest",
                str(out_mp4),
            ])

            out_b64 = base64.b64encode(out_mp4.read_bytes()).decode("utf-8")
            srt_text = build_srt(segments)

            gc.collect()
            if DEVICE == "cuda":
                torch.cuda.empty_cache()

            return {
                "video_base64": out_b64,
                "srt": srt_text,
                "segments_count": len(segments),
            }
    except Exception as e:
        return {"error": str(e), "traceback": traceback.format_exc()}


runpod.serverless.start({"handler": handler})
