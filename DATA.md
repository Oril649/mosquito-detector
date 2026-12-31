# Data

No audio is stored in this repository. `make data` downloads a subset (about 1.4 GB of traffic, 0.7 GB on
disk), converts it to 8 kHz mono and lists every clip in [data/manifest.csv](data/manifest.csv).

| Source | Used for | Licence | Part used |
|---|---|---|---|
| [HumBugDB](https://doi.org/10.5281/zenodo.4904800) | mosquitoes, and background from the same places | CC BY 4.0 | 2,220 of 9,295 labelled segments |
| [DEMAND](https://doi.org/10.5281/zenodo.1227121) | rooms, offices, streets, traffic | CC BY 4.0 | microphone 1 of 17 places, 5 minutes each |
| [MIMII](https://doi.org/10.5281/zenodo.3384388) | industrial fans | CC BY-SA 4.0 | 115 clips of normal fans (6 dB version), channel 1 |
| [Mini LibriSpeech](https://www.openslr.org/31/) dev-clean-2 | speech | CC BY 4.0 | up to 14 sentences per speaker |

Changes made: a subset was chosen, one channel kept, resampled to 8 kHz, saved as 16 bit. For training and for
the noise test, sounds were also cut into windows and mixed. The pictures in `docs/img` are drawn from HumBugDB.

ESC-50 was considered and not used: as a whole it is licensed for non-commercial use only.

## Split

The unit is a **session**: one place on one day (HumBugDB), one speaker, one room or one fan machine.
A session is always in one split only.

| Split | Used for | Content |
|---|---|---|
| train | learning | Tanzania (25 of 42 cup days, 8 field days), Kenya, Thailand, London, 8 rooms, 2 fans, 13 speakers |
| val | choosing settings and thresholds | other days in Tanzania and Kenya, 3 rooms, 1 fan, 5 speakers |
| test | final result, same sites on new days | other days in Tanzania and Kenya, 6 rooms, 1 fan, 8 speakers |
| test_new_site | final result, unseen place | everything from Oxford |

`scripts/evaluate.py` stops if a session, a recording name or an identical sound is in two splits.
Limits of this split: mosquitoes from one lab colony or the same phone can appear on different days, and the
Thailand recordings carry only one placeholder date, so all of them are in training.

HumBugDB segments labelled `audio` (unclear content) and mosquito segments shorter than 1.1 s are not used.

## Citations

- Kiskin I., Wang L., Sinka M., Cobb A. D., Gutteridge B., Zilli D., Rafique W., Dam R., Marinos T., Li Y.,
  Killeen G., Msaky D., Kaindoa E., Willis K., Roberts S. J. *HumBugDB: a large-scale acoustic mosquito
  dataset.* NeurIPS 2021 Datasets and Benchmarks. Zenodo, doi:10.5281/zenodo.4904800
- Thiemann J., Ito N., Vincent E. *DEMAND: a collection of multi-channel recordings of acoustic noise in
  diverse environments.* Zenodo, 2013, doi:10.5281/zenodo.1227121
- Purohit H., Tanabe R., Ichige K., Endo T., Nikaido Y., Suefusa K., Kawaguchi Y. *MIMII Dataset: Sound
  Dataset for Malfunctioning Industrial Machine Investigation and Inspection.* 2019, doi:10.5281/zenodo.3384388
- Panayotov V., Chen G., Povey D., Khudanpur S. *LibriSpeech: an ASR corpus based on public domain audio
  books.* ICASSP 2015
