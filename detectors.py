"""Image, audio and video analysis. Models download on first use."""
import io, os, shlex, shutil, subprocess
from functools import lru_cache
import cv2
import numpy as np
from PIL import Image, ImageChops, ImageOps

# Two image models cross-check each other; set FAST=1 to use only the first (quicker).
IMAGE_MODELS = os.getenv("IMAGE_MODELS", "haywoodsloan/ai-image-detector-deploy,Ateeqq/ai-vs-human-image-detector").split(",")
if os.getenv("FAST") == "1":
    IMAGE_MODELS = IMAGE_MODELS[:1]
AUDIO_MODEL = os.getenv("AUDIO_MODEL", "MelodyMachine/Deepfake-audio-detection-V2")
CATNET_CMD = os.getenv("CATNET_CMD")  # e.g. python C:/CAT-Net/export_mask.py {input} {output}
MAX_AUDIO_SECONDS = 300
FAKE = {"artificial", "fake", "ai", "spoof", "synthetic"}
REAL = {"real", "human", "hum", "bonafide", "bona-fide"}
# EXIF orientation tag -> the PIL operation that displays the image upright
ORIENT = {2: 0, 3: 3, 4: 1, 5: 5, 6: 4, 7: 6, 8: 2}

@lru_cache
def model(task, name):
    import torch
    from transformers import pipeline
    return pipeline(task, model=name, device=0 if torch.cuda.is_available() else -1)

@lru_cache
def lama_model():
    from simple_lama_inpainting import SimpleLama
    return SimpleLama()

def fake_score(predictions):
    scores = {p["label"].lower(): float(p["score"]) for p in predictions}
    for label, score in scores.items():
        if label in FAKE:
            return score
        if label in REAL:
            return 1 - score
    raise ValueError(f"Unknown model labels: {list(scores)}")

def image_scores(images):
    """One row of fake scores per model, computed in batches."""
    return np.array([[fake_score(p) for p in model("image-classification", m)(images, batch_size=8)]
                     for m in IMAGE_MODELS])

def combine(scores):
    """Stay below the 0.7 'fake' line unless every model reaches it."""
    mean = scores.mean(axis=0)
    return np.where(scores.min(axis=0) < .7, np.minimum(mean, .69), mean)

def warm_up():
    for task, name in [("image-classification", m) for m in IMAGE_MODELS] + [("audio-classification", AUDIO_MODEL)]:
        try:
            model(task, name)
        except Exception as e:
            print(f"Could not load {name}: {e}")

def safe(fn, notes, what):
    try:
        return fn()
    except Exception as e:
        notes.append(f"{what} unavailable: {e}")

def upright(array, tag):
    """Rotate or flip a map made from the stored pixels to match the displayed image."""
    if tag not in ORIENT:
        return array
    return np.array(Image.fromarray(array).transpose(Image.Transpose(ORIENT[tag])))

def ela(img):
    buf = io.BytesIO()
    img.save(buf, "JPEG", quality=90)
    diff = np.asarray(ImageChops.difference(img, Image.open(buf)), np.float32).max(axis=2)
    return np.clip(diff * 255 / max(np.percentile(diff, 99), 1), 0, 255).astype(np.uint8)

def catnet_mask(path, size, out_dir):
    out = os.path.join(out_dir, "mask.png")
    cmd = [a.replace("{input}", os.path.abspath(path)).replace("{output}", os.path.abspath(out))
           for a in shlex.split(CATNET_CMD)]
    subprocess.run(cmd, check=True, timeout=600)
    return np.array(Image.open(out).convert("L").resize(size, Image.NEAREST))

def analyze_image(path, out_dir):
    notes, files = [], {}
    with Image.open(path) as source:
        tag = source.getexif().get(274, 1)
        is_jpeg = source.format in ("JPEG", "MPO")
    img = ImageOps.exif_transpose(Image.open(path)).convert("RGB")
    raw = Image.open(path).convert("RGB")  # unrotated: keeps the JPEG grid for ELA
    rgb = np.array(img)
    scores = safe(lambda: image_scores([img]), notes, "AI detector")
    ai = None if scores is None else float(combine(scores)[0])
    disagree = scores is not None and float(np.ptp(scores)) > .5
    if disagree:
        notes.append("The image models disagree, so the AI result is uncertain.")

    e = upright(ela(raw), tag)
    Image.fromarray(e).save(f"{out_dir}/ela.png"); files["ELA map"] = "ela.png"
    heat = cv2.applyColorMap(cv2.GaussianBlur(e, (0, 0), 5), cv2.COLORMAP_JET)[:, :, ::-1]
    heat = np.ascontiguousarray(heat)
    Image.fromarray(cv2.addWeighted(rgb, .6, heat, .4, 0)).save(f"{out_dir}/heat.png")
    files["ELA heatmap (hint only)"] = "heat.png"
    notes.append("ELA maps show bright areas even in untouched images; they are not proof of editing.")
    if not is_jpeg:
        notes.append("This is not a JPEG, so the ELA maps are of little use.")

    mask = None
    if CATNET_CMD:
        mask = safe(lambda: catnet_mask(path, raw.size, out_dir), notes, "CAT-Net")
    else:
        notes.append("CAT-Net is not configured, so edited regions cannot be located.")

    edited, boxes = None, []
    if mask is not None:
        binary = (upright(mask, tag) > 127).astype(np.uint8) * 255
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = [c for c in contours if cv2.contourArea(c) > binary.size * .001]
        marked = rgb.copy()
        for c in contours:
            x, y, w, h = cv2.boundingRect(c)
            boxes.append({"x": x, "y": y, "width": w, "height": h})
            cv2.rectangle(marked, (x, y), (x + w, y + h), (255, 0, 0), 3)
        cv2.drawContours(marked, contours, -1, (255, 255, 0), 2)
        Image.fromarray(marked).save(f"{out_dir}/marked.png"); files["Modified regions"] = "marked.png"
        edited = float((binary > 0).mean())
        if boxes:
            def lama():
                grown = cv2.dilate(binary, np.ones((9, 9), np.uint8))
                lama_model()(img, Image.fromarray(grown)).crop((0, 0, *img.size)).save(f"{out_dir}/lama.png")
                files["AI reconstruction (NOT the original)"] = "lama.png"
            safe(lama, notes, "LaMa")

    if ai is not None and ai >= .7 and not disagree:
        verdict = "Likely AI-generated"
    elif boxes:
        verdict = "Possibly edited or object removed"
    elif ai is not None and ai <= .3 and edited is not None and not disagree:
        verdict = "No strong signs of manipulation"
    elif ai is not None and ai <= .3 and edited is None and not disagree:
        verdict = "No strong signs of AI generation (editing not checked)"
    else:
        verdict = "Inconclusive"
    return {"verdict": verdict, "ai_score": ai, "edited_area": edited, "regions": boxes,
            "files": files, "notes": notes}

def ffmpeg_path():
    """Use FFmpeg from PATH, otherwise the copy bundled with imageio-ffmpeg."""
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()

def decode_audio(path):
    # read one second past the limit, so we can tell whether anything was cut off
    p = subprocess.run([ffmpeg_path(), "-v", "error", "-i", path, "-t", str(MAX_AUDIO_SECONDS + 1),
                        "-ac", "1", "-ar", "16000", "-f", "f32le", "-"],
                       capture_output=True, check=True, timeout=300)
    return np.frombuffer(p.stdout, np.float32)

def spectrogram(wave, out):
    hop = max(160, len(wave) // 1200)
    frames = [wave[i:i + 512] * np.hanning(512) for i in range(0, len(wave) - 512, hop)]
    db = 20 * np.log10(np.abs(np.fft.rfft(frames)).T[::-1] + 1e-6)
    db = np.clip((db - db.max() + 80) * 255 / 80, 0, 255).astype(np.uint8)
    cv2.imwrite(out, cv2.resize(cv2.applyColorMap(db, cv2.COLORMAP_MAGMA), (1200, 320)))

def verdict_from(timeline, label):
    if not timeline:
        return "Inconclusive"
    high = [t for t in timeline if t["score"] >= .7]
    if len(high) >= min(len(timeline), max(1 if label == "synthetic speech" else 3, len(timeline) // 10)):
        return f"Suspected {label} in {len(high)} of {len(timeline)} segments"
    return "No strong signs of AI generation" if max(t["score"] for t in timeline) <= .3 else "Inconclusive"

def analyze_audio(path, out_dir):
    notes, timeline, sr = [], [], 16000
    wave = decode_audio(path)
    if len(wave) < sr:
        raise ValueError("Audio must be at least 1 second long")
    truncated = len(wave) > MAX_AUDIO_SECONDS * sr
    if truncated:
        wave = wave[:MAX_AUDIO_SECONDS * sr]
        notes.append(f"Only the first {MAX_AUDIO_SECONDS // 60} minutes of audio were analysed.")
    spectrogram(wave, f"{out_dir}/spec.png")
    def run():
        clf = model("audio-classification", AUDIO_MODEL)
        parts = [(i, wave[i:i + 5 * sr]) for i in range(0, len(wave), 5 * sr)]
        parts = [(i, c.copy()) for i, c in parts if len(c) >= sr and np.sqrt(np.mean(c ** 2)) > .005]
        if parts:
            for (i, c), p in zip(parts, clf([c for _, c in parts], batch_size=8)):
                timeline.append({"start": i / sr, "end": (i + len(c)) / sr, "score": fake_score(p)})
    safe(run, notes, "Audio detector")
    notes.append("The audio model screens for synthetic speech; it does not locate splices or cuts.")
    verdict = verdict_from(timeline, "synthetic speech")
    if truncated:
        verdict += f" (first {MAX_AUDIO_SECONDS // 60} minutes only)"
    return {"verdict": verdict, "timeline": timeline,
            "files": {"Spectrogram": "spec.png"}, "notes": notes}

def analyze_video(path, out_dir):
    notes, timeline, files = [], [], {}
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total <= 0:
        raise ValueError("Cannot read video")
    def run():
        frames, times = [], []
        for n in np.unique(np.linspace(0, total - 1, 30).astype(int)):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(n))
            ok, frame = cap.read()
            if ok:
                frames.append(Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)))
                times.append(float(n / fps))
        scores = combine(image_scores(frames))
        timeline.extend({"start": t, "end": t, "score": float(v)} for t, v in zip(times, scores))
        best = int(scores.argmax())
        frames[best].save(f"{out_dir}/frame.png")
        files["Highest-scoring frame"] = "frame.png"
    safe(run, notes, "Video detector")
    cap.release()
    notes.append("Video is screened frame by frame; temporal and face-swap analysis are not included.")
    result = {"verdict": verdict_from(timeline, "AI frames"), "timeline": timeline,
              "files": files, "notes": notes}
    audio = safe(lambda: analyze_audio(path, out_dir), notes, "Audio track")
    if audio:
        result["audio_verdict"] = audio["verdict"]
        result["audio_timeline"] = audio["timeline"]
        files.update(audio["files"]); notes += audio["notes"]
    return result
