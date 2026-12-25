import os, glob, subprocess

os.makedirs("clips_15fps", exist_ok=True)
clips = sorted(glob.glob("trimmed_raw/*.mp4"))
print(f"Memproses {len(clips)} klip ke clips_15fps (15 FPS, sisi pendek 720p, tanpa audio)...")

for idx, src in enumerate(clips, 1):
    fname = os.path.basename(src)
    dst = os.path.join("clips_15fps", fname)
    cmd = [
        "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
        "-i", src,
        "-t", "60",
        "-vf", "fps=15,scale='if(lt(iw,ih),720,-2)':'if(lt(iw,ih),-2,720)'",
        "-c:v", "libx264", "-crf", "23", "-preset", "fast",
        "-an", dst
    ]
    subprocess.run(cmd, check=True)
    if idx % 20 == 0 or idx == len(clips):
        print(f"  Selesai {idx}/{len(clips)} klip")

print("\n[SELESAI] Semua klip final siap di folder: D:\\dataset_banjir\\clips_15fps")
