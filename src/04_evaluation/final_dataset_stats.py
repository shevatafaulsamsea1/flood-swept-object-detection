import os, glob, cv2
import pandas as pd

clips = sorted(glob.glob("clips_15fps/*.mp4"))
rows = []
for path in clips:
    fname = os.path.basename(path)
    clip_id = os.path.splitext(fname)[0]
    vid_id = clip_id.rsplit("_s", 1)[0]
    cap = cv2.VideoCapture(path)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    dur = frames / fps if fps > 0 else 0
    cap.release()
    rows.append({
        "clip_id": clip_id, "video_id": vid_id,
        "fps": round(fps, 2), "width": w, "height": h,
        "short_side": min(w, h), "duration_sec": round(dur, 2),
        "frames": frames
    })

df_clips = pd.DataFrame(rows)
df_clips.to_csv("final_clips_summary.csv", index=False)

print("=== STATISTIK FINAL DATASET (CLIPS_15FPS) ===")
print(f"Unique Source Videos [N3] : {df_clips['video_id'].nunique()}")
print(f"Total Final Clips [V]     : {len(df_clips)}")
print(f"Total Duration            : {df_clips['duration_sec'].sum():.1f} detik ({df_clips['duration_sec'].sum()/60:.2f} menit)")
print(f"Total Frames (15 FPS)     : {df_clips['frames'].sum():,}")
print(f"Clip Duration (sec)       -> Min: {df_clips['duration_sec'].min()}, Median: {df_clips['duration_sec'].median():.2f}, Max: {df_clips['duration_sec'].max()}")
print(f"Short Side (px)           -> Unique values: {sorted(df_clips['short_side'].unique().tolist())}")
