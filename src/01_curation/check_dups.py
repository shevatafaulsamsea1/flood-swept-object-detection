import os, glob, subprocess, tempfile, shutil, cv2
import pandas as pd
from PIL import Image
import imagehash

files = sorted(glob.glob("raw_videos/*.mp4"))
total = len(files)
print(f"Memeriksa {total} video (mode cepat ffmpeg)...")

meta_rows = []
hashes_dict = {}
tmp_dir = tempfile.mkdtemp()

try:
    for idx, path in enumerate(files, 1):
        vid = os.path.splitext(os.path.basename(path))[0]
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()

        dur = frames / fps if fps > 0 else 0
        meta_rows.append({
            "video_id": vid,
            "native_fps": round(fps, 2),
            "width": w,
            "height": h,
            "native_short_side_px": min(w, h),
            "duration_s": round(dur, 1)
        })

        # Ekstrak 1 frame/detik (maks 20 detik pertama) pakai ffmpeg jauh lebih cepat
        v_tmp = os.path.join(tmp_dir, vid)
        os.makedirs(v_tmp, exist_ok=True)
        subprocess.run([
            "ffmpeg", "-y", "-i", path, "-t", "20",
            "-vf", "fps=1,scale=160:-1", f"{v_tmp}/f_%02d.jpg"
        ], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

        v_hashes = [imagehash.phash(Image.open(img)) for img in sorted(glob.glob(f"{v_tmp}/*.jpg"))]
        hashes_dict[vid] = v_hashes
        if idx % 20 == 0 or idx == total:
            print(f"Progres: {idx}/{total} video selesai...")
finally:
    shutil.rmtree(tmp_dir, ignore_errors=True)

meta_df = pd.DataFrame(meta_rows)
meta_df.to_csv("native_metadata.csv", index=False)

vids = list(hashes_dict.keys())
dup_rows = []
for i in range(len(vids)):
    for j in range(i + 1, len(vids)):
        h1, h2 = hashes_dict[vids[i]], hashes_dict[vids[j]]
        if not h1 or not h2:
            continue
        min_dist = min(a - b for a in h1 for b in h2)
        if min_dist <= 10:
            dup_rows.append({"video_1": vids[i], "video_2": vids[j], "min_hamming_dist": min_dist})

dup_df = pd.DataFrame(dup_rows).sort_values("min_hamming_dist") if dup_rows else pd.DataFrame(columns=["video_1", "video_2", "min_hamming_dist"])
dup_df.to_csv("duplicate_candidates.csv", index=False)

print("\n=== HASIL METADATA ASLI (UNTUK TABLE III) ===")
print(f"FPS Asli        -> Min: {meta_df['native_fps'].min()}, Median: {meta_df['native_fps'].median()}, Max: {meta_df['native_fps'].max()}")
print(f"Short Side (px) -> Min: {meta_df['native_short_side_px'].min()}, Median: {meta_df['native_short_side_px'].median()}, Max: {meta_df['native_short_side_px'].max()}")
print(f"\n=== KANDIDAT DUPLIKAT DITEMUKAN: {len(dup_df)} PASANG ===")
if len(dup_df) > 0:
    print(dup_df.to_string(index=False))
