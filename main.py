import datetime, hashlib, io, json, os, re, shutil, sqlite3, subprocess, threading, traceback, uuid
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response
from PIL import Image
from reportlab.lib.pagesizes import A4
from reportlab.lib.utils import ImageReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
import detectors

MAX_MB = {"image": 100, "audio": 100, "video": 500}
MAX_PIXELS = 40_000_000
TYPES = {"image": {".jpg", ".jpeg", ".png", ".webp"}, "audio": {".wav", ".mp3", ".flac", ".m4a"},
         "video": {".mp4", ".avi", ".mov", ".mkv"}}
PRIVATE = {"path", "config"}  # kept in the database, not sent to the browser
Image.MAX_IMAGE_PIXELS = MAX_PIXELS
os.makedirs("uploads", exist_ok=True); os.makedirs("results", exist_ok=True)

# optional Unicode TrueType font for reports, e.g. REPORT_FONT=C:/Windows/Fonts/Nirmala.ttf
FONT = "Helvetica"
if os.getenv("REPORT_FONT"):
    try:
        pdfmetrics.registerFont(TTFont("ReportFont", os.getenv("REPORT_FONT")))
        FONT = "ReportFont"
    except Exception as e:
        print(f"Could not load REPORT_FONT: {e}")

def db(sql, args=()):
    con = sqlite3.connect("forensics.db")
    try:
        with con:
            return con.execute(sql, args).fetchall()
    finally:
        con.close()

db("CREATE TABLE IF NOT EXISTS cases(id TEXT PRIMARY KEY, sha256 TEXT, data TEXT)")
db("CREATE INDEX IF NOT EXISTS cases_sha ON cases(sha256)")  # faster lookup of earlier results
analysis_lock = threading.Lock()
app = FastAPI(title="Media Forensics")
detectors.warm_up()
# lets the page also run from VS Code Live Server (port 5500)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"http://(localhost|127\.0\.0\.1):5500",
                   allow_methods=["*"])

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def config_id():
    """Readable settings for the report; the CAT-Net command is hashed to hide local paths."""
    catnet = hashlib.sha256(detectors.CATNET_CMD.encode()).hexdigest()[:8] if detectors.CATNET_CMD else "off"
    return f"v6|image={','.join(detectors.IMAGE_MODELS)}|audio={detectors.AUDIO_MODEL}|catnet={catnet}"

def public(r):
    return {k: v for k, v in r.items() if k not in PRIVATE}

def save_case(r):
    db("INSERT INTO cases VALUES(?,?,?)", (r["id"], r["sha256"], json.dumps(r)))

def check_image(path):
    try:
        with Image.open(path) as im:
            width, height = im.size
    except Image.DecompressionBombError:
        raise HTTPException(413, f"Image is larger than {MAX_PIXELS:,} pixels")
    except Exception:
        raise HTTPException(400, "Not a readable image")
    if width * height > MAX_PIXELS:
        raise HTTPException(413, f"Image is larger than {MAX_PIXELS:,} pixels")

def has_audio(path):
    p = subprocess.run([detectors.ffmpeg_path(), "-hide_banner", "-i", path],
                       capture_output=True, timeout=60)
    return re.search(rb"Stream #.*Audio:", p.stderr) is not None

def clean_notes(result, kind, path):
    """Log error details locally and keep them out of responses and reports."""
    silent = False
    if kind == "video" and any(n.startswith("Audio track unavailable") for n in result["notes"]):
        try:
            silent = not has_audio(path)
        except Exception:
            traceback.print_exc()
    notes = []
    for note in result["notes"]:
        if silent and note.startswith("Audio track unavailable"):
            note = "This video has no audio track."
        elif " unavailable: " in note:
            print(note)
            note = note.split(" unavailable: ")[0] + " unavailable."
        notes.append(note)
    result["notes"] = notes

def reuse(sha, kind, config, rid, name, path):
    """Make a new case from a complete earlier analysis of the same bytes."""
    for (old,) in db("SELECT data FROM cases WHERE sha256=?", (sha,)):
        r = json.loads(old)
        src = f"results/{r['id']}"
        if (r.get("config") != config or r["kind"] != kind or not os.path.isdir(src)
                or any("unavailable" in n for n in r["notes"])):
            continue
        shutil.copytree(src, f"results/{rid}")
        r.update(reused_from=r.get("reused_from", r["id"]),
                 analysed_at=r.get("analysed_at", r["timestamp"]),
                 id=rid, filename=name, path=path, timestamp=now())
        save_case(r)
        return r

def load(rid):
    rows = db("SELECT data FROM cases WHERE id=?", (rid,))
    if not rows:
        raise HTTPException(404, "Result not found")
    return json.loads(rows[0][0])

@app.get("/")
def home():
    return FileResponse("static/index.html")

@app.post("/analyze")
def analyze(file: UploadFile = File(...)):
    name = os.path.basename(file.filename or "file")
    ext = os.path.splitext(name)[1].lower()
    kind = next((k for k, v in TYPES.items() if ext in v), None)
    if not kind:
        raise HTTPException(415, "Unsupported format")

    # save in 1 MB chunks so large videos aren't held in memory
    rid = uuid.uuid4().hex
    limit = MAX_MB[kind] * 1024 * 1024
    temp = f"uploads/{rid}.part"
    digest, size = hashlib.sha256(), 0
    try:
        with open(temp, "wb") as f:  # exact uploaded bytes, never modified
            while chunk := file.file.read(1024 * 1024):
                size += len(chunk)
                if size > limit:
                    break
                digest.update(chunk)
                f.write(chunk)
        if size == 0 or size > limit:
            raise HTTPException(413, f"File must be between 1 byte and {MAX_MB[kind]} MB")
        if kind == "image":
            check_image(temp)
        sha = digest.hexdigest()
        path = f"uploads/{sha}{ext}"
        if not os.path.exists(path):
            os.replace(temp, path)
    finally:
        if os.path.exists(temp):
            os.remove(temp)

    config = config_id()
    with analysis_lock:  # one analysis at a time, so models don't compete for memory
        cached = reuse(sha, kind, config, rid, name, path)
        if cached:
            return public(cached)
        out = f"results/{rid}"
        os.makedirs(out)
        try:
            result = getattr(detectors, f"analyze_{kind}")(path, out)
        except Exception as e:
            traceback.print_exc()  # full error details in the terminal only
            shutil.rmtree(out, ignore_errors=True)  # don't leave failed output behind
            if isinstance(e, (ValueError, subprocess.CalledProcessError)):
                raise HTTPException(400, f"Could not read this {kind}. It may be damaged or too short.")
            raise HTTPException(500, "Analysis failed. See the server log.")
        clean_notes(result, kind, path)
        result.update(config=config, id=rid, kind=kind, filename=name, sha256=sha, path=path,
                      timestamp=now())
        save_case(result)
        return public(result)

@app.get("/favicon.ico", include_in_schema=False)
def favicon():
    return Response(status_code=204)

@app.get("/original/{rid}")
def original(rid: str):
    r = load(rid)
    return FileResponse(r["path"], filename=r["filename"], content_disposition_type="inline")

@app.get("/result/{rid}/{name}")
def output(rid: str, name: str):
    if name not in load(rid)["files"].values():
        raise HTTPException(404, "File not found")
    return FileResponse(f"results/{rid}/{name}")

@app.get("/report/{rid}")
def report(rid: str):
    r = load(rid)
    buf = io.BytesIO()
    c = canvas.Canvas(buf, pagesize=A4)
    y = A4[1] - 40

    def line(text):
        nonlocal y
        # wrap by drawn width, so wide characters don't run off the page
        while text:
            end = len(text)
            while end > 1 and pdfmetrics.stringWidth(text[:end], FONT, 11) > A4[0] - 80:
                end -= 1
            if y < 40:
                c.showPage(); y = A4[1] - 40
            c.setFont(FONT, 11)
            c.drawString(40, y, text[:end]); y -= 14
            text = text[end:]

    line("Digital Media Forensic Report")
    for key in ["id", "filename", "kind", "sha256", "timestamp", "analysed_at", "reused_from",
                "config", "verdict", "audio_verdict", "ai_score", "edited_area"]:
        if r.get(key) is not None:
            line(f"{key}: {r[key]}")
    for b in r.get("regions", []):
        line(f"Region: x={b['x']} y={b['y']} w={b['width']} h={b['height']}")
    for title, key in [("Timeline", "timeline"), ("Audio timeline", "audio_timeline")]:
        if r.get(key):
            line(f"{title}:")
            for t in r[key]:
                line(f"{t['start']:.1f}s to {t['end']:.1f}s: score {t['score']:.2f}")
    for note in r["notes"] + ["Automated probabilistic screening, not proof. Expert review required."]:
        line(note)
    for label, name in r["files"].items():
        im = Image.open(f"results/{rid}/{name}")
        im.thumbnail((500, 300))
        if y - im.height < 60:
            c.showPage(); y = A4[1] - 40
        line(label)
        c.drawImage(ImageReader(im), 40, y - im.height, im.width, im.height)
        y -= im.height + 20
    c.save()
    return Response(buf.getvalue(), media_type="application/pdf",
                    headers={"Content-Disposition": f"attachment; filename=report_{rid[:8]}.pdf"})
