# Mosquito detector

A small neural network that hears the wingbeat of a mosquito. The network takes 5.2 KB, the code is plain C++,
and it is meant for an ESP32 with a digital microphone.

![Spectrogram of a real mosquito and of background from the same place](docs/img/spectrogram.png)

*Left: a flying mosquito is a wobbling tone with evenly spaced overtones. Right: background from the same place.
Both recordings are from [HumBugDB](DATA.md) and were not used for training.*

**Status:** the detector works on held-out recordings on a computer. It has **not been run on a real ESP32 or
microphone yet**, and it still gives too many false alarms for daily use (see [Results](#results)).

## Quick start

Needs Python 3.10 and a C++ compiler (Mac or Linux). The environment takes about 1 GB.

```bash
make setup
```

```bash
make demo
```

The demo runs the same C++ code that is meant for the ESP32. It downloads two short held-out recordings: one with a
mosquito, one without. Try your own sound with `make demo FILE=my_sound.wav`.

| Command | What it does |
|---|---|
| `make test` | runs all tests (22) |
| `make data` | downloads the recordings, about 1.4 GB of traffic, 0.7 GB on disk |
| `make train` | trains and makes the 8-bit network, about 15 minutes on one core |
| `make evaluate` | measures everything below again |

## How it works

```
microphone 24 kHz -> filter, 8 kHz -> 32 spectra x 40 bands -> 3 small convolutions -> score -> 3 in a row = alarm
```

1. **Features.** One decision looks at 1.06 s of sound: 32 short spectra, each summed into 40 frequency bands.
   The average is removed, so loudness does not matter.
2. **Classic baseline.** Looks for a tone of 280-920 Hz with overtones that stand out of the noise. No learning.
3. **Small network.** Three 3x3 convolutions and one output, 4,849 numbers.
4. **8 bit.** The trained network is changed to whole numbers. Python and C++ give identical scores for the same input.
5. **Alarm.** Three positive decisions in a row, about 1.5 s of mosquito.

**Fair comparison.** Both methods use the same 1.06 s windows. Their settings and thresholds were chosen on the same
validation data with the same rule: at most 1% false positives, averaged over the kinds of background. The test
recordings were scored after all settings were fixed, and nothing was tuned afterwards.

**No leaks.** Recordings are split by session (one place on one day, one speaker, one room, one fan), never by clip.
Oxford was kept out completely, as an unseen place. See [DATA.md](DATA.md).

## Results

| Test set | Method | Recall | Precision* | AUC | False alarms per hour |
|---|---|---|---|---|---|
| Same sites, new days (2.35 h background) | Classic baseline | 3% | 39% | 0.73 | 18.7 |
| | Small network | 69% | 92% | 0.90 | 43.8 |
| | **Small network, 8 bit** | **69%** | **92%** | **0.90** | **44.3** |
| New site, Oxford (0.59 h background) | Classic baseline | 16% | 99% | 0.89 | 0.0 |
| | Small network | 64% | 99% | 0.89 | 6.8 |
| | **Small network, 8 bit** | **63%** | **99%** | **0.89** | **6.8** |

Recall and precision count windows of 1.06 s. \*Precision as if mosquito and background were equally common; with the
real mix of the first test set it is 75%. A real room has far more background, so there it would be lower.
The recall depends a lot on the recording day: the 95% range is 48-85% (same sites) and 32-95% (Oxford).
The three-in-a-row alarm goes off in 55% and 70% of the mosquito recordings that are long enough.

What this shows:

- Changing to 8 bit costs nothing measurable.
- At the chosen threshold the network finds far more mosquitoes than the baseline.
- In Oxford both methods **rank** sounds equally well (same AUC). The baseline mostly loses because one fixed
  threshold does not suit every place.

### Results by sound (8-bit network)

| Mosquitoes | Found | | Background | Windows wrong | False alarms per hour |
|---|---|---|---|---|---|
| Oxford, in a cup | 93% | | Speech | 0% | 0 |
| Tanzania, in a cup | 85% | | Tanzania, cup room | 0.7% | 5 |
| Tanzania, field, phone | 73% | | Oxford, phone | 0.5% | 5 |
| Kenya, cage, phone | 17% | | Kenya, phone | 1.6% | 10 |
| Oxford, cage, phone | 0.5% | | Rooms and streets | 4.6% | 36 |
| | | | Tanzania, field, phone | 6.6% | 59 |
| | | | Unseen fan | 58% | 414 |

### Added noise

![Windows called mosquito at different noise levels](docs/img/noise.png)

Real test mosquitoes were mixed with unseen noise. In rooms and streets, the share found falls from 41% to 26% when
the noise is as loud as the mosquito, and to 6% at -10 dB. **The rising lines for the fan are not a success:** the
detectors mistake that fan itself for a mosquito. (The starting point is below the recall in the table because here
every recording counts once, and many short ones come from the difficult cage recordings.)

### Where it fails

![Two missed recordings and one false alarm](docs/img/failures.png)

- **Fans.** The test fan hums at about 285 Hz with overtones, the same pattern as a wingbeat. It causes 46 of the
  104 false alarms in only 7 minutes of sound. Training had only two fan machines.
- **Phones next to a cage.** The wingbeat is hardly visible even in the spectrogram.
- **False alarms.** Even without the fan there are about 26 per hour. That is too many for a device in a bedroom.

A mistake found on the way: the first network called *all* background from one phone "mosquito", because training had
many mosquitoes but little background from that phone. Fixed with more background from it, the same places for both
classes, and random changes of the microphone's sound. This was found and fixed on validation data.

## Size and memory

| | |
|---|---|
| Network, 8 bit | 5.2 KB (19.4 KB with normal numbers) |
| Work for one decision | about 184,000 multiplications, every 0.5 s |
| Working memory of the detector | 21.7 KB, plus about 16 KB for reading the microphone |
| Total flash on the ESP32 | not measured |
| Speed on the ESP32 | not measured |
| Detection with a real microphone | not measured |

Memory was measured by compiling the C++ classes on a Mac; the microphone buffers are calculated.

## ESP32

`firmware/` is a PlatformIO project for an ESP32 with one ICS-43434 microphone (clock 26, word select 25, data 27).

```bash
pio run -d firmware
```

The full ESP32 build has **not been done yet**: the tools did not fit the space limit of this project. The GitHub
Actions workflow builds it and runs the tests, but **it has not run on GitHub yet**. The shared C++ code is compiled
and tested on the computer.

## Limits

- Not tested: other insects, music, fans at home, real distance to a microphone.
- Mosquitoes in a cup are close to the microphone. In a room they are much quieter.
- Only two training runs were compared (validation AUC 0.937 and 0.932), so small differences mean little.
- It only says "mosquito or not", not the species.

## Files

| | |
|---|---|
| `mosquito/` | Python: features, baseline, network, 8-bit maths, metrics |
| `cpp/` | the detector for the ESP32, and `host.cpp` to run it on a computer |
| `firmware/` | reads the microphone and shows the alarm |
| `scripts/` | download, train, evaluate, demo |
| `EXPLAIN.md` | how each part works and why |

## Licence

Code: [MIT](LICENSE). The recordings belong to their authors and have their own licences: [DATA.md](DATA.md).
Built with help from Claude Code.
