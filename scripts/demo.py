"""Run the ESP32 code on this computer with one sound.

    make demo                      a real mosquito and a real background that were not used for training
    make demo FILE=my_sound.wav    your own recording (any format soundfile can read)
"""
import subprocess
import sys
from pathlib import Path

import soundfile as sf

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]
import get_data                                                                # noqa: E402

SAMPLES = [("Mosquito", "222524"), ("Background, no mosquito", "220037")]      # HumBugDB numbers


def sample(number):
    """Take the clip from data/clips, or download just this one (less than 2 MB)."""
    path = ROOT / "data" / "clips" / "humbug" / f"{number}.wav"
    for part in range(1, 5):
        if path.exists():
            break
        url = get_data.HUMBUG.format(part)
        info = get_data.zip_index(url).get(f"{number}.wav")
        for _, data in get_data.zip_members(url, [info] if info else []):
            get_data.to_clip(data, path)
    return path


def first_seconds(path, seconds=8):
    """Keep the output short."""
    short = ROOT / "build" / path.name
    sf.write(short, sf.read(path, dtype="int16", frames=seconds * 8000)[0], 8000, subtype="PCM_16")
    return short


def main():
    if sys.argv[1:]:
        path = ROOT / "build" / "demo.wav"
        get_data.to_clip(Path(sys.argv[1]).read_bytes(), path)
        sounds = [(sys.argv[1], path)]
    else:
        sounds = [(f"{name} (HumBugDB {number}, CC BY 4.0), first 8 s", first_seconds(sample(number))) for name, number in SAMPLES]
    for name, path in sounds:
        print(f"\n{name}", flush=True)
        subprocess.run([ROOT / "build" / "host", "demo", path], check=True)


if __name__ == "__main__":
    main()
