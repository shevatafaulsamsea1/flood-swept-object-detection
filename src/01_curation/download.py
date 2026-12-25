import os
import pandas as pd
import yt_dlp

df = pd.read_excel("protokol_dataset_banjir_gabungan.xlsx", sheet_name="Videos")
included = df[df["include"].astype(str).str.strip().str.upper() == "Y"].copy()
print(f"Total video yang akan diunduh: {len(included)}")

ydl_opts = {
    "format": "bestvideo[ext=mp4]+bestaudio[ext=m4a]/best[ext=mp4]/best",
    "merge_output_format": "mp4",
    "outtmpl": "raw_videos/%(id)s.%(ext)s",
    "ignoreerrors": True,
    "noplaylist": True,
    "sleep_interval": 2,
    "max_sleep_interval": 5,
}

failed_ids = []
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    for _, row in included.iterrows():
        vid = str(row["video_id"]).strip()
        url = str(row["url_or_id"]).strip()
        target = os.path.join("raw_videos", f"{vid}.mp4")

        if os.path.exists(target) and os.path.getsize(target) > 0:
            print(f"[SKIP] {vid}.mp4 sudah ada.")
            continue

        print(f"[DOWNLOAD] {vid} -> {url}")
        ydl.download([url])
        if not os.path.exists(target):
            failed_ids.append(vid)

print("\n=== SELESAI ===")
print(f"Gagal/dihapus ({len(failed_ids)}): {failed_ids}")
