"""Test the detectors on labelled files.

Put files in  testset/real/  and  testset/fake/  then run:  python evaluate.py testset
"""
import collections, csv, os, sys, tempfile, traceback
import detectors

TYPES = {"image": {".jpg", ".jpeg", ".png", ".webp"}, "audio": {".wav", ".mp3", ".flac", ".m4a"},
         "video": {".mp4", ".avi", ".mov", ".mkv"}}

def run(root):
    rows = []
    for truth in ("real", "fake"):
        for folder, _, names in os.walk(os.path.join(root, truth)):
            for name in sorted(names):
                ext = os.path.splitext(name)[1].lower()
                kind = next((k for k, v in TYPES.items() if ext in v), None)
                if not kind:
                    continue
                path = os.path.join(folder, name)
                print("Analysing", path)
                try:
                    with tempfile.TemporaryDirectory() as out:
                        r = getattr(detectors, f"analyze_{kind}")(path, out)
                    failed = any("unavailable" in n for n in r["notes"])
                    scores = [t["score"] for t in r.get("timeline", [])]
                    score = r.get("ai_score") if kind == "image" else max(scores, default=None)
                    rows.append({"file": path, "kind": kind, "truth": truth, "verdict": r["verdict"],
                                 "audio_verdict": r.get("audio_verdict", ""), "score": score,
                                 "incomplete": failed})
                except Exception:
                    traceback.print_exc()
    return rows

def summarise(rows):
    for kind in TYPES:
        for truth in ("real", "fake"):
            group = [r for r in rows if r["kind"] == kind and r["truth"] == truth]
            if group:
                print(f"\n{truth} {kind} files: {len(group)}")
                # drop the segment counts so that similar verdicts are grouped together
                counts = collections.Counter(r["verdict"].split(" in ")[0] for r in group)
                for verdict, n in counts.most_common():
                    print(f"  {n:4d}  {verdict}")

    images = [r for r in rows if r["kind"] == "image" and r["score"] is not None]
    real = [r["score"] for r in images if r["truth"] == "real"]
    fake = [r["score"] for r in images if r["truth"] == "fake"]
    if real and fake:
        print("\nImage AI score at different thresholds")
        print("threshold  real flagged as fake  fake caught")
        for t in (.3, .5, .6, .7, .8, .9):
            print(f"{t:9.1f}  {sum(s >= t for s in real) / len(real):20.0%}  "
                  f"{sum(s >= t for s in fake) / len(fake):11.0%}")

def main():
    if len(sys.argv) != 2 or not os.path.isdir(sys.argv[1]):
        sys.exit("Usage: python evaluate.py <folder containing real/ and fake/>")
    rows = run(sys.argv[1])
    if not rows:
        sys.exit("No supported files found in real/ or fake/")
    with open("evaluation.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)
    summarise(rows)
    incomplete = sum(r["incomplete"] for r in rows)
    if incomplete:
        print(f"\nWarning: {incomplete} files had a check that was unavailable (see the 'incomplete' column).")

if __name__ == "__main__":
    main()
