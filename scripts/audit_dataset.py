import csv
import json
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"

videos_dir = DATA / "raw" / "videos"
annotations_dir = DATA / "annotations" / "temporal_annotations"
landmarks_dir = DATA / "landmarks" / "mp_hands"

videos = sorted(
    p for p in videos_dir.rglob("*")
    if p.is_file() and p.suffix.lower() in {".avi", ".mp4"}
)

annotations = sorted(annotations_dir.glob("*.txt"))
landmarks = sorted(landmarks_dir.rglob("*.json"))

print("=" * 60)
print("IPN HANDS DATASET AUDIT")
print("=" * 60)

print("\n1. FILE COUNTS")
print(f"Videos:      {len(videos)}")
print(f"Annotations: {len(annotations)}")
print(f"Landmarks:   {len(landmarks)}")

print("\n2. VIDEO EXTENSIONS")
extensions = {}
for p in videos_dir.rglob("*"):
    if p.is_file():
        ext = p.suffix.lower() or "[no extension]"
        extensions[ext] = extensions.get(ext, 0) + 1
print(extensions)

print("\n3. FILENAME MATCHING")
video_stems = {p.stem for p in videos}
annotation_stems = {p.stem for p in annotations}
landmark_stems = {p.stem for p in landmarks}

common = video_stems & annotation_stems & landmark_stems

print(f"Matching all three: {len(common)}")
print(f"Videos without annotation: {len(video_stems - annotation_stems)}")
print(f"Videos without landmarks: {len(video_stems - landmark_stems)}")
print("Example video names:", [p.name for p in videos[:5]])

print("\n4. TRAIN / TEST SPLITS")
for name in ["train_list.txt", "test_list.txt"]:
    path = DATA / "annotations" / "splits" / name
    if path.exists():
        lines = [
            line.strip()
            for line in path.read_text(encoding="utf-8-sig").splitlines()
            if line.strip()
        ]
        print(f"{name}: {len(lines)} entries")
        print("First entries:", lines[:5])
    else:
        print(f"MISSING: {path}")

print("\n5. CLASSES")
classes_path = DATA / "annotations" / "classes.txt"
if classes_path.exists():
    with classes_path.open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    print(f"Total classes: {len(rows)}")
    for row in rows:
        print(row)

print("\n6. FRAME COUNTS")
counts_path = DATA / "annotations" / "frame_counts.csv"
if counts_path.exists():
    with counts_path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f):
            if i >= 8:
                break
            print(line.rstrip())

print("\n7. ANNOTATION EXAMPLE")
if annotations:
    path = annotations[0]
    print("File:", path.name)
    print(path.read_text(encoding="utf-8-sig").splitlines()[:10])

print("\n8. LANDMARK JSON EXAMPLE")
if landmarks:
    path = landmarks[0]
    print("File:", path.name)
    try:
        obj = json.loads(path.read_text(encoding="utf-8"))
        print("Top-level type:", type(obj).__name__)

        if isinstance(obj, dict):
            print("Keys:", list(obj.keys())[:20])
            for key, value in list(obj.items())[:8]:
                if isinstance(value, list):
                    print(f"{key}: list, length={len(value)}")
                    if value:
                        print("  First item:", str(value[0])[:300])
                elif isinstance(value, dict):
                    print(f"{key}: dict, keys={list(value.keys())[:10]}")
                else:
                    print(f"{key}: {str(value)[:200]}")
        elif isinstance(obj, list):
            print("List length:", len(obj))
            if obj:
                print("First item:", str(obj[0])[:500])
    except Exception as e:
        print("JSON ERROR:", repr(e))

print("\n9. VIDEO READ TEST (FIRST 5)")
for path in videos[:5]:
    cap = cv2.VideoCapture(str(path))
    opened = cap.isOpened()

    if opened:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        ok, frame = cap.read()
        print(
            f"{path.name}: opened={opened}, first_frame={ok}, "
            f"resolution={width}x{height}, fps={fps}, frames={frames}"
        )
    else:
        print(f"{path.name}: FAILED TO OPEN")

    cap.release()

print("\n10. AUDIT SUMMARY")
print(f"Expected videos: 200 | Found: {len(videos)}")
print(f"Expected annotations: 200 | Found: {len(annotations)}")
print(f"Expected landmarks: 200 | Found: {len(landmarks)}")
print(f"Fully matching filenames: {len(common)}")

print("\nAUDIT FINISHED")
