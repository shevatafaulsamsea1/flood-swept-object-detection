import zipfile, glob
import xml.etree.ElementTree as ET

zips = glob.glob("annotations_raw/*.zip")
print(f"Jumlah file ZIP di annotations_raw: {len(zips)}")

for zpath in zips:
    with zipfile.ZipFile(zpath, "r") as z:
        xml_files = [f for f in z.namelist() if f.endswith(".xml")]
        if not xml_files:
            print(f"[WARNING] Tidak ada XML di {zpath}")
            continue
        root = ET.fromstring(z.read(xml_files[0]))
        tracks = root.findall(".//track")
        print(f"\nFile: {zpath} -> Total Track: {len(tracks)}")
        for tr in tracks:
            tid = tr.attrib.get("id")
            label = tr.attrib.get("label")
            boxes = tr.findall("box")
            states = sorted(set(
                attr.text for b in boxes for attr in b.findall("attribute")
                if attr.attrib.get("name") == "state"
            ))
            print(f"  - Track #{tid} | label: {label} | jumlah frame: {len(boxes)} | state: {states}")
