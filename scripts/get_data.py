"""Download only the recordings we need, convert them to 8 kHz mono and write data/manifest.csv.

The full archives are more than 15 GB. A zip file has its table of contents at the end, so we
read that first and then ask the server for just the byte ranges of the files we want.

    python scripts/get_data.py            download (run it again to continue after a break)
    python scripts/get_data.py --size     only show how much would be downloaded
"""
import csv
import io
import random
import re
import ssl
import struct
import sys
import tarfile
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from collections import defaultdict
from math import gcd
from pathlib import Path

import certifi
import numpy as np
import soundfile as sf
from scipy.signal import resample_poly

RATE = 8000
ROOT = Path(__file__).resolve().parents[1]
CLIPS = ROOT / "data" / "clips"
MANIFEST = ROOT / "data" / "manifest.csv"

HUMBUG = "https://zenodo.org/api/records/4904800/files/humbugdb_neurips_2021_{}.zip/content"
HUMBUG_CSV = "https://zenodo.org/api/records/4904800/files/neurips_2021_zenodo_0_0_1.csv/content"
DEMAND = "https://zenodo.org/api/records/1227121/files/{}_16k.zip/content"
MIMII = "https://zenodo.org/api/records/3384388/files/6_dB_fan.zip/content"
SPEECH = ["https://openslr.elda.org/resources/31/dev-clean-2.tar.gz",
          "https://openslr.trmal.net/resources/31/dev-clean-2.tar.gz"]

# Whole rooms, fan machines and speakers belong to one split only.
DEMAND_SPLIT = {
    "train": ["DKITCHEN", "OMEETING", "NFIELD", "NRIVER", "PRESTO", "TMETRO", "TCAR", "STRAFFIC"],
    "val": ["OHALLWAY", "NPARK", "TBUS"],
    "test": ["DLIVING", "DWASHING", "OOFFICE", "PCAFETER", "SPSQUARE", "PSTATION"],
}
FAN_SPLIT = {"id_00": "train", "id_02": "train", "id_04": "val", "id_06": "test"}
FAN_CLIPS = {"train": 25, "val": 25, "test": 40}      # clips of 10 s per machine

# Most segments to take per session (= one site on one day): (mosquito, background)
LIMIT = {"tanzania_cup": (9, 9), "tanzania_field": (50, 9), "thailand_cup": (120, 120),
         "kenya_culture": (90, 40), "oxford_cup": (16, 9), "oxford_culture": (99, 99),
         "london_culture": (99, 99)}
MIN_SECONDS, MAX_SECONDS = 1.1, 600


# ---------- reading from the web ----------

def fetch(url, first=None, last=None):
    """Return the bytes first..last (or everything) and the total size. Waits when asked to."""
    headers = {"User-Agent": "Mozilla/5.0 (dataset subset downloader)"}
    if first is not None:
        headers["Range"] = f"bytes={first}-{last}"
    context = ssl.create_default_context(cafile=certifi.where())
    for attempt in range(8):
        try:
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, context=context, timeout=60) as reply:
                body = reply.read()
                total = re.search(r"/(\d+)$", reply.headers.get("Content-Range", ""))
                return body, int(total.group(1)) if total else len(body)
        except urllib.error.HTTPError as error:
            if error.code not in (429, 500, 502, 503, 504):
                raise
            wait = int(error.headers.get("Retry-After") or 20)
        except (urllib.error.URLError, OSError):
            wait = 10
        print(f"  server busy, waiting {wait} s")
        time.sleep(wait + 1)
    raise RuntimeError(f"could not download {url}")


class WebFile(io.RawIOBase):
    """Just enough of a file for zipfile to read the table of contents."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        self.size = fetch(url, 0, 0)[1]

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, offset, whence=0):
        self.pos = offset + (0, self.pos, self.size)[whence]
        return self.pos

    def read(self, n=-1):
        n = self.size - self.pos if n < 0 else min(n, self.size - self.pos)
        if n == 0:
            return b""
        data = fetch(self.url, self.pos, self.pos + n - 1)[0]
        self.pos += n
        return data


def fetch_large(url, path, piece=8_000_000):
    """Download in pieces into path, continuing where an earlier run stopped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    total = fetch(url, 0, 0)[1]
    while (done := path.stat().st_size if path.exists() else 0) < total:
        with open(path, "ab") as f:
            f.write(fetch(url, done, min(done + piece, total) - 1)[0])
    return path


def zip_index(url):
    return {info.filename: info for info in zipfile.ZipFile(WebFile(url)).infolist()}


def zip_members(url, infos, gap=300_000, most=8_000_000):
    """Yield (name, bytes). Files close together in the archive share one request."""
    size = lambda i: 30 + len(i.filename.encode()) + 200 + i.compress_size
    groups, end = [], None
    for info in sorted(infos, key=lambda i: i.header_offset):
        start = info.header_offset
        if groups and start - end < gap and start + size(info) - groups[-1][0].header_offset < most:
            groups[-1].append(info)
        else:
            groups.append([info])
        end = start + size(info)
    for group in groups:
        base = group[0].header_offset
        block, _ = fetch(url, base, group[-1].header_offset + size(group[-1]))
        for info in group:
            at = info.header_offset - base
            name_len, extra_len = struct.unpack("<HH", block[at + 26:at + 30])
            at += 30 + name_len + extra_len
            raw = block[at:at + info.compress_size]
            data = raw if info.compress_type == 0 else zlib.decompress(raw, -15)
            if zlib.crc32(data) != info.CRC:
                raise RuntimeError(f"damaged download: {info.filename}")
            yield info.filename, data


# ---------- our own clip format: 8 kHz, one channel, 16 bit ----------

def to_clip(data, path):
    audio, rate = sf.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio[:, 0]
    if rate != RATE:
        g = gcd(rate, RATE)
        audio = resample_poly(audio, RATE // g, rate // g)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(path, np.clip(audio, -1, 1), RATE, subtype="PCM_16")


# ---------- which recordings, and in which split ----------

def site_of(row):
    place = {"Tanzania": "tanzania", "Thailand": "thailand", "Kenya": "kenya", "USA": "atlanta"}
    site = place.get(row["country"]) or ("london" if "London" in row["place"] else "oxford")
    return f"{site}_{row['location_type']}"


def humbug_split(site, day, tanzania):
    """Every (site, day) is in one split. Oxford is never used for training or tuning."""
    if site.startswith("oxford"):
        return "test_new_site"
    if site == "tanzania_cup":
        return tanzania[day]
    held_out = {"kenya_culture": {"25-07-16": "val", "26-07-16": "val",
                                  "31-05-16": "test", "16-08-16": "test"},
                "tanzania_field": {"22-11-20": "val", "23-11-20": "val",
                                   "26-11-20": "test", "27-11-20": "test"}}
    return held_out.get(site, {}).get(day, "train")


def choose_humbug():
    rows = list(csv.DictReader(io.StringIO(fetch(HUMBUG_CSV)[0].decode("utf-8-sig"))))
    rng = random.Random(1)
    days = sorted({r["record_datetime"][:8] for r in rows if site_of(r) == "tanzania_cup"})
    rng.shuffle(days)
    tanzania = {d: "test" if i < 9 else "val" if i < 17 else "train" for i, d in enumerate(days)}
    sessions = defaultdict(list)
    for r in rows:
        ok = MIN_SECONDS <= float(r["length"]) <= MAX_SECONDS or r["sound_type"] == "background"
        if r["sound_type"] in ("mosquito", "background") and site_of(r) in LIMIT and ok:
            sessions[site_of(r), r["record_datetime"][:8], r["sound_type"]].append(r)
    chosen = []
    for (site, day, kind), group in sorted(sessions.items()):
        limit = LIMIT[site][kind == "background"]
        for r in rng.sample(group, min(limit, len(group))):
            chosen.append(dict(id=r["id"], file=f"humbug/{r['id']}.wav", source="humbugdb",
                               site=site, session=f"{site}_{day}", recording=r["name"],
                               label=int(kind == "mosquito"), species=r["species"],
                               split=humbug_split(site, day, tanzania)))
    return chosen


def get_humbug():
    chosen = choose_humbug()
    wanted = {f"{r['id']}.wav": r for r in chosen if not (CLIPS / r["file"]).exists()}
    for part in range(1, 5):
        if not wanted:
            break
        url = HUMBUG.format(part)
        infos = [i for name, i in zip_index(url).items() if name in wanted]
        print(f"HumBugDB part {part}: {len(infos)} files, {sum(i.compress_size for i in infos) / 1e6:.0f} MB", flush=True)
        for name, data in zip_members(url, infos):
            to_clip(data, CLIPS / wanted[name]["file"])
    return chosen


def get_demand():
    rows = []
    for split, rooms in DEMAND_SPLIT.items():
        for room in rooms:
            row = dict(file=f"demand/{room}.wav", source="demand", site="demand", session=room,
                       recording=room, label=0, species="", split=split)
            rows.append(row)
            if (CLIPS / row["file"]).exists():
                continue
            url = DEMAND.format(room)
            infos = [i for name, i in zip_index(url).items() if name.endswith("ch01.wav")]
            print(f"DEMAND {room}", flush=True)
            for _, data in zip_members(url, infos):
                to_clip(data, CLIPS / row["file"])
    return rows


def get_fans():
    rows, index = [], None
    if not (CLIPS / "fan" / "complete.txt").exists():
        index = zip_index(MIMII)
    for machine, split in FAN_SPLIT.items():
        for k in range(FAN_CLIPS[split]):
            rows.append(dict(file=f"fan/{machine}_{k:08d}.wav", source="mimii_fan", site="mimii_fan",
                             session=f"fan_{machine}", recording=f"{machine}_{k}", label=0, species="", split=split))
    if index:
        infos, target = [], {}
        for row in rows:
            machine, number = row["file"][4:9], row["file"][10:18]
            name = f"fan/{machine}/normal/{number}.wav"
            if not (CLIPS / row["file"]).exists():
                infos.append(index[name])
                target[name] = row["file"]
        print(f"MIMII fan: {len(infos)} files, {sum(i.compress_size for i in infos) / 1e6:.0f} MB", flush=True)
        for name, data in zip_members(MIMII, infos):
            to_clip(data, CLIPS / target[name])
        (CLIPS / "fan" / "complete.txt").write_text("ok\n")
    return rows


def get_speech():
    folder = CLIPS / "speech"
    if not (folder / "complete.txt").exists():
        for url in SPEECH:
            try:
                print("speech: 126 MB", flush=True)
                archive = fetch_large(url, ROOT / "data" / "downloads" / "dev-clean-2.tar.gz")
                break
            except RuntimeError as error:
                print(error)
        by_speaker = defaultdict(list)
        with tarfile.open(archive) as tar:
            for member in tar:
                if member.name.endswith(".flac"):
                    speaker = Path(member.name).name.split("-")[0]
                    if len(by_speaker[speaker]) < 14:
                        by_speaker[speaker].append(member.name)
                        to_clip(tar.extractfile(member).read(), folder / (Path(member.name).stem + ".wav"))
        (folder / "complete.txt").write_text("ok\n")
        archive.unlink()
    files = sorted(folder.glob("*.wav"))
    speakers = sorted({f.name.split("-")[0] for f in files})
    random.Random(2).shuffle(speakers)
    cut_test, cut_val = len(speakers) // 3, len(speakers) // 2
    split = {s: "test" if i < cut_test else "val" if i < cut_val else "train" for i, s in enumerate(speakers)}
    return [dict(file=f"speech/{f.name}", source="librispeech", site="librispeech",
                 session=f"speaker_{f.name.split('-')[0]}", recording=f.stem, label=0, species="",
                 split=split[f.name.split("-")[0]]) for f in files]


def show_size():
    wanted = {f"{r['id']}.wav" for r in choose_humbug()}
    parts = [zip_index(HUMBUG.format(p)) for p in range(1, 5)]
    humbug = sum(i.compress_size for part in parts for name, i in part.items() if name in wanted)
    print(f"HumBugDB {humbug / 1e6:.0f} MB in {len(wanted)} files, DEMAND about 17 x 7 MB, "
          f"fans about {sum(FAN_CLIPS[s] for s in FAN_SPLIT.values()) * 1.9:.0f} MB, speech 126 MB")


def main():
    if "--size" in sys.argv:
        return show_size()
    parts = {"humbug": get_humbug, "demand": get_demand, "fan": get_fans, "speech": get_speech}
    only = sys.argv[1:]                      # e.g. "demand" downloads just that part
    rows = []
    for name, get in parts.items():
        if not only or name in only:
            rows += get()
    if only:
        return
    for r in rows:
        r["seconds"] = round(sf.info(CLIPS / r["file"]).duration, 2)
    fields = ["file", "source", "site", "session", "recording", "label", "species", "split", "seconds"]
    with open(MANIFEST, "w", newline="") as f:
        writer = csv.DictWriter(f, fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"{len(rows)} clips, {sum(r['seconds'] for r in rows) / 3600:.1f} h -> {MANIFEST}")


if __name__ == "__main__":
    main()
