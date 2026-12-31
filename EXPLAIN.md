# How it works

Read this with the code open. Each part names its file.

## The parts

### 1. Data and split: `scripts/get_data.py`, `data/manifest.csv`
A zip file has its table of contents at the end. The script reads only that, then asks the server for just the parts
of the file it needs. So 1.4 GB is downloaded, not more than 15 GB.

**Why split by session?** Two clips from one recording share the same mosquito, microphone and room. If one is in
training and the other in the test, the network can win by remembering, and the result looks better than it is.

### 2. Features: `mosquito/features.py`, `cpp/features.h`
- 512 samples (64 ms) go into an FFT, which shows how strong each frequency is. The next FFT starts 256 samples later.
- A Hann window fades each piece in and out. Without it, hard edges smear a tone over many frequencies.
- 257 frequencies are summed into 40 bands. The bands are narrow at low pitch, where wingbeats are, and wide above.
- The logarithm makes quiet and loud sounds comparable. Subtracting the average removes the loudness.
- 32 of these spectra make one picture of 32 x 40 numbers. It covers 1.056 s.

**Why 8 kHz?** It keeps sound up to 4 kHz. Wingbeats are about 300-900 Hz, so several overtones fit. Less data means
less memory and less work.

### 3. Baseline: `mosquito/baseline.py`
For every possible pitch from 280 to 920 Hz it checks how far the tone and its overtones rise above the noise near
them. The best pitch gives the score. The drone's own detector (`wingbeat.h`) uses the same idea with four microphones
and more steps over time, so this baseline does not measure how good the drone's detector is.

**Why have it?** If a simple rule is just as good, a network is not needed. In Oxford it ranks sounds equally well.

### 4. Network: `mosquito/net.py`
Three convolution layers look for small patterns, like a line at a certain pitch. Each layer halves the picture and
finds larger patterns. The result is averaged over time, but not over pitch, because pitch matters. One last layer
turns 120 numbers into one score.

**Why so small?** It must fit an ESP32, and we have few independent sessions, so a big network would memorise them.

### 5. Training: `mosquito/data.py`, `scripts/train.py`
Every training window is picked by place first, then day, then clip, so a large site does not dominate. Half of the
windows get extra noise. A random smooth change of the 40 bands imitates other microphones.

**The mistake that taught me most.** The first network gave a score above 0 to 100% of the background from one phone.
Training had many mosquitoes from that phone but only 4 minutes of background, so "this phone" meant "mosquito". The
overall validation AUC (0.937) did not show it; looking at each site did. After the fix it was 12%. The validation day
for that phone changed too, so the two numbers are not an exact comparison.

### 6. Threshold and alarm: `mosquito/metrics.py`
The network gives a score, not a yes or no. The threshold is the lowest score with at most 1% false positives on the
validation background. An alarm needs three positive decisions in a row, because one short noise should not count.

### 7. 8 bit: `mosquito/quantize.py`, `cpp/network.h`
A number is stored as `scale x whole number`. Example: with scale 0.02, the weight 0.5 becomes 25. Each output channel
has its own scale. After a layer the sum is multiplied by a fixed whole number and shifted 24 bits, which replaces a
multiplication with a fraction. Results below 0 become 0, which is also the ReLU.

**Why write it by hand and not use TensorFlow Lite Micro?** The network has only one layer type and one output. About
50 lines of C++ do it, with no library, and Python can check every number. For a larger network I would use the library.

### 8. ESP32: `cpp/detector.h`, `firmware/src/main.cpp`
The microphone runs at 24 kHz. A low-pass filter and "keep every third sample" give 8 kHz. Without the filter, a
7.5 kHz sound would appear as a false 500 Hz tone (aliasing). A test checks exactly this.
The maths does not use any Arduino function, so the same files run on a computer and can be tested there.

## Words to know

| Word | Meaning |
|---|---|
| Recall | share of mosquito windows that were found |
| Precision | share of "mosquito" answers that were right |
| Spectrogram | picture of how strong each frequency is over time |
| Overtone, harmonic | tone at 2x, 3x ... the basic pitch |
| Batch norm | keeps numbers in a layer in a good range while training; folded into the weights afterwards |
| Quantisation | storing numbers with fewer bits |
