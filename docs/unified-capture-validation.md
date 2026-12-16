# Unified capture hardware validation

## RVC4 raw-ToF routing fix

The production recorder now assigns dedicated camera-processing paths only
when raw ToF is requested on RVC4 with a detected ToF sensor: ToF path 0,
calibration-defined left path 2, and right path 1. RGB retains automatic routing.
The guard leaves RVC2 and standard RVC4 capture unchanged. Six regression tests
passed on DepthAI 3.13.0, including platform, raw flag, ToF presence, and swapped
stereo-role coverage. Independent code review found no issues.

Hardware retest: OAK-4-LITE-TOF-POE, OS 1.49.1, DepthAI 3.13.0,
10 FPS request, three-second warmup, five DAI frames per stream. Tested
`capture_data.py` SHA-256:
`85af9d713f7885a87c48f8cff3807a87358ac8f55469848e3ee576bc419446c4`.

| Test | Result |
| --- | --- |
| Raw ToF capture | Pass: five RGB, left, right, ToF depth and raw ToF frames |
| Native stereo replay of raw-mode archive | Pass: five nonzero 1280 × 800 depth maps |
| Standard capture regression | Pass: five RGB, left, right and ToF depth frames |
| Archive and preview checks | Pass: all 45 DAI files reload; both contact sheets decode |

This supersedes the earlier raw-mode timeout below. Raw-mode saved stereo frames
were 1.0–1.5 seconds apart and ToF frames about 0.4–0.5 seconds apart; successful
capture does not establish sustained 10 FPS. No device OS or bootloader changed.

## DepthAI 3.13.0 DAI-only round before the routing fix

Tested on 2026-12-16 with stable DepthAI **3.13.0**, recorder commit
`0a6c1fad62086a656f56b6310b05b1afe9309347`, and cv-methods commit
`e309713d622454ee79c864e565fea9b03c5cb415`. Capture metadata and replay
runtime logs/run metadata verified the SDK version. All five recorder regression
tests passed. No NPY capture was rerun in this round.

| Device | OS version | DAI capture | Raw ToF DAI | Native stereo replay | Neural replay |
|---|---|---|---|---|---|
| RVC2 OAK-TOF | N/A | Pass | Pass | Pass: standard and raw | N/A |
| RVC2 OAK-D-SR-POE | N/A | Pass | Pass | Pass: standard and raw | N/A |
| RVC4 OAK-4-LITE-W-POE | 1.47.0 | Pass | N/A | Pass | Pass |
| RVC4 OAK4-D-PRO-W | 1.49.1 | Pass | N/A | Pass | Pass |
| RVC4 OAK4-S | 1.48.0 | Pass | N/A | N/A: RGB only | N/A |
| RVC4 OAK-4-FFC-AMAZON-SKU-E | 1.50.0 | Pass | N/A | N/A: one mono sensor | N/A |
| RVC4 OAK-4-LITE-TOF-POE | 1.49.1 | Pass | Fail: no stereo pairs before timeout | Pass: standard | Pass: standard |
| USB RVC2 OAK-D-PRO | N/A | Pass | N/A | Pass | N/A |

The eight included standard DAI captures and both RVC2 raw-ToF captures passed. Each
completed archive saved exactly five frames per stream after a three-second
warmup, with calibration, complete metadata and readable contact-sheet preview.
The USB OAK-D-PRO environment was upgraded from 3.10.0 to 3.13.0 using a binary
wheel without dependency updates; a rollback wheel and dependency snapshot
were retained. No capture code, device OS or bootloader was changed for this round.

The eight included stereo-bearing successful archives generated five finite,
nonzero native stereo depth maps each (40 maps). All three included RVC4
neural replays produced five nonzero maps each (15 maps).

OAK-4-D-W is excluded from further testing and the current matrix at the user's
request: it faces a dark room with noisy, obstructed views. Historical capture
and stereo replay passed, but neural depth was all zero on two runs. A later
investigation found confidence below the default threshold of 125. This is not
classified as an SDK defect; the historical artifacts are retained.

The extra RVC4 Lite ToF raw capture failed: RGB, ToF depth and raw payloads
saved five frames each, but stereo saved zero pairs before the timeout. The
archive remained incomplete. No unsupported low-FPS retry was performed.
OAK-D-SR-POE still reported a 100 Mbit/s link; sequence gaps included up to
700 ms between decoded ToF frames and 2000 ms between raw payloads. The
requested 10 FPS is not a measured sustained capture rate.

## Earlier SDK rounds

Automated tests passed for all five focused recorder cases.

Tested on 2026-12-16 with DepthAI 3.12.1. Recorder source commit
`b45e0f9`, `capture_data.py` SHA-256
`b0d966ef0ed895924d9e27bb8d9b057317a1fabafa52c52121c91bbca563da6f`.
Depth generation used cv-methods commit `e309713d622454ee79c864e565fea9b03c5cb415`.

## Initial capture and replay

| Device | OS version | DAI capture | NPY capture | Raw ToF DAI capture |
| --- | --- | --- | --- | --- |
| RVC2 OAK-TOF | N/A | Pass | Pass | Pass |
| RVC2 OAK-D-SR-POE | N/A | Pass | Not run | Blocked |
| RVC4 OAK-4-LITE-W-POE | 1.47.0 | Pass | Pass | N/A |
| RVC4 OAK-4-D-W | 1.44.0 | Pass | Not run | N/A |
| RVC4 OAK4-D-PRO-W | 1.49.1 | Pass | Not run | N/A |
| RVC4 OAK4-S | 1.48.0 | Not run | Pass | N/A |
| RVC4 OAK-4-FFC-AMAZON-SKU-E | 1.50.0 | Not run | Pass | N/A |
| USB RVC2 | N/A | Blocked | Blocked | Not run |
| RVC4 ToF (model unverified) | Unknown | Blocked | Blocked | Blocked |
| Standard stereo camera (model unverified) | Unknown | Blocked | Blocked | Not run |

| Capture device | DAI stereo replay | NPY stereo replay | Raw ToF DAI stereo replay | DAI neural replay | NPY neural replay |
| --- | --- | --- | --- | --- | --- |
| RVC2 OAK-TOF | Blocked | Pass | Pass | N/A | N/A |
| RVC2 OAK-D-SR-POE | Blocked | Not run | Blocked | N/A | N/A |
| RVC4 OAK-4-LITE-W-POE | Pass | Pass | N/A | Pass | Pass |
| RVC4 OAK-4-D-W | Pass | Not run | N/A | Pass | Not run |
| RVC4 OAK4-D-PRO-W | Pass | Not run | N/A | Pass | Not run |
| RVC4 OAK4-S | N/A | N/A | N/A | N/A | N/A |
| RVC4 OAK-4-FFC-AMAZON-SKU-E | N/A | N/A | N/A | N/A | N/A |
| USB RVC2 | Blocked | Blocked | Not run | N/A | N/A |
| RVC4 ToF (model unverified) | Blocked | Blocked | Blocked | Blocked | Blocked |
| Standard stereo camera (model unverified) | Blocked | Blocked | Not run | Not run | Not run |

Stereo and neural replay used the same platform as the capture in this table.
The OAK4-S NPY run included a zero-warmup control.

Successful captures contained five files per stream. The artifact audit reloaded
each image and depth map, parsed every calibration file, checked that each
original single-stream preview PNG was nonblank, and matched those image previews
pixel-for-pixel to their first archived frame. The subsequent contact-sheet preview
change is validated separately below. The two stereo files in each pair shared a filename
timestamp. Recorded left/right timestamps retained their native skew, at most
30 µs in the audited runs. Both RVC2 ToF devices produced 640 × 480 RAW16
unfiltered and filtered depth with identical device timestamps. Stereo image
files were 1280 × 800. RGB previews used 1280 × 720 where present.

| ToF camera | Nonzero pixels, raw → filtered | Median nonzero depth, raw → filtered |
| --- | --- | --- |
| OAK-TOF | 50.0–50.6% → 70.0–72.2% | 2237–2240 mm → 2253–2263 mm |
| OAK-D-SR-POE | 61.2–62.4% → 76.6–81.1% | 4098–4129 mm → 4401–4437 mm |

On the same RGB camera, the first saved sequence was 30 with the default
three-second warmup and 0 with `--warmup 0`. The sequences and device timestamps
also exposed frame gaps in several captures. Five saved frames is a file-count
guarantee, and the 10 FPS setting is a request to the pipeline.

With the default 10 FPS request on OAK-TOF, all five sensor payloads
reloaded as 9,850,880-byte RAW10 frames.
Their sequence numbers were consecutive and the first-to-last device
timestamp span was 0.8 seconds, consistent with roughly 49 MB/s during that
short raw-stream sample. This does not establish sustained throughput.
The OAK-D-SR-POE raw option succeeded on an earlier implementation revision.
Two attempts on the tested revision failed during SDK boot discovery before
the capture pipeline started.

Each successful stereo replay produced five finite depth maps with nonzero
pixels on its 1280 × 800 output grid. Neural depth produced five finite
maps with nonzero pixels on its 768 × 480 output grid. Native RVC2 stereo
replay also encountered intermittent SDK device discovery failures. As an archive portability check, RVC4 stereo replay succeeded for every saved
capture containing a stereo pair, including the RVC2 archives.

## RVC2 bootloader retest

The retest used DepthAI 3.12.1 and recorder commit `97afca5`, with the same
cv-methods revision. Both cameras initially reported network factory bootloader
0.0.28. The SDK utility wrote its bundled 0.0.29 to the recoverable user slot.

| Device | Before | After reboot |
| --- | --- | --- |
| OAK-TOF | Factory 0.0.28 | Pass: running user bootloader 0.0.29 |
| OAK-D-SR-POE | Factory 0.0.28 | Fail: running factory 0.0.28 after the user image was registered |

The factory bootloader is the recovery path if the user bootloader fails to
start. [Luxonis Bootloader documentation](https://docs.luxonis.com/software-v3/depthai/depthai-components/bootloader)

The OAK-D-SR-POE utility acknowledged the write, then exhausted its
post-reboot verification attempts. A later idle read reported factory
0.0.28. Its registered user image size and checksum matched the
OAK-TOF's active user image.

| Device | Mode | DAI capture | DAI native stereo | NPY capture | NPY native stereo |
| --- | --- | --- | --- | --- | --- |
| OAK-TOF | Standard | Pass | Pass | Pass | Pass |
| OAK-TOF | Raw ToF | Pass | Pass | Pass | Pass |
| OAK-D-SR-POE | Standard | Pass | Pass | Fail | Blocked |
| OAK-D-SR-POE | Raw ToF | Pass | Pass | Pass | Pass |
| OAK-D-SR-POE | Standard, 2 FPS control | Not run | Not run | Pass | Pass |

Each passing capture saved five frames per stream and its calibration
JSON matched the pre-update export byte for byte. Each passing native
stereo run produced five finite 1280 × 800 depth maps containing nonzero
pixels. Replay run metadata verified the same RVC2 device that recorded
each capture.

The standard OAK-D-SR-POE NPY retry reached pipeline startup, then the
SDK reported XLink stream errors and a device crash. The recorder marked
the archive incomplete. The SDK reported 100 Mbit/s Ethernet for this
camera. Both raw samples contained five 9,850,880-byte RAW10 payloads, with
sequence gaps across 3.80 seconds for DAI and 4.20 seconds for NPY.

For the OAK-D-SR-POE retry, select the device by its verified device ID
in both commands below, even though the recorder's argument is named
`--ip`. The timeouts are in milliseconds. Use `--platform rvc2` on
the replay command to assert the connected platform.

```bash
export DEPTHAI_SEARCH_TIMEOUT=15000 DEPTHAI_BOOTUP_TIMEOUT=25000
# Use --ip "<verified-device-id>" with capture_data.py.
# Use --device-ip "<verified-device-id>" --platform rvc2 with generate.py.
```

## OAK-D-SR-POE rerun on 2026-12-16

The later rerun used DepthAI 3.12.1, recorder revision `28ae1cb`, and the
same cv-methods revision. The camera reported factory bootloader 0.0.28
before testing. The SDK reported 100 Mbit/s Ethernet during native replay.

| Mode | DAI capture | DAI native stereo | NPY capture | NPY native stereo |
| --- | --- | --- | --- | --- |
| Standard | Pass | Pass | Pass | Pass |
| Raw ToF | Pass | Pass | Pass | Pass |

All four capture cases passed at the default 10 FPS request with a
three-second warmup. Each saved five frames from the left and right cameras
and the filtered and unfiltered ToF streams. Raw ToF cases also saved five
9,850,880-byte RAW10 payloads. Each preview reloaded as a nonblank PNG,
and all four calibration exports matched the pre-update copy byte for byte.

The standard NPY case previously failed during streaming. In this rerun
its five stereo pairs spanned 6.6 seconds with frame sequence gaps. The
maximum left–right timestamp skew across all four captures was 24 µs.

All four same-device native RVC2 stereo replays produced five finite
1280 × 800 depth maps containing nonzero pixels. Raw NPY replay needed
one retry after SDK boot discovery failed.

## Additional RVC4 ToF retest

OAK-4-LITE-TOF-POE (OAK4-LITE-TOF R1), OS 1.49.1, DepthAI 3.12.1,
recorder commit `97afca5`.

| Test | DAI | NPY |
| --- | --- | --- |
| Standard RGB, left, right and ToF depth capture | Pass | Pass |
| Native RVC4 stereo replay | Pass | Pass |
| Combined raw ToF and stereo capture, 10 FPS | Fail | Fail |
| Raw ToF at 2 FPS | Fail: unsupported sensor rate | Not run |

Each standard capture saved five frames per stream and a contact-sheet preview.
ToF depth was 804 × 672 RAW16, with 68.4–70.6% nonzero pixels and nonzero
median depth 1.875–1.883 m. Each standard archive generated five finite
1280 × 800 stereo maps with nonzero pixels on RVC4.

Both raw capture attempts saved five RGB, ToF depth and raw frames but no
stereo pairs before their 15/20-second timeout. The archives remained incomplete.
Raw frames were RAW10, 1344 × 7244, with 19,472,384 payload bytes per frame.
Sequence gaps were observed. A 2 FPS control was rejected before capture:
the sensor supports 10–30 FPS. Combined raw and stereo capture is not validated
on this device; lowering the requested rate below 10 FPS is not supported.

## Coverage limits

The originally requested RVC4 ToF camera remained busy/unavailable; the
additional RVC4 ToF device was tested as described above. Its combined raw
and stereo capture failed, and sustained payload throughput remains unverified. A requested additional stereo endpoint
was absent from SDK discovery and could not be identified for safe capture.
The audit checked saved PNG previews. Live display was outside this headless run.

## USB RVC2 retest

After USB access was fixed, the attached camera identified itself as an
**OAK-D-PRO** (RVC2): IMX378 RGB on CAM_A and OV9282 mono sensors on CAM_B/C.
The Jetson's existing DepthAI 3.10.0 environment recorded separate five-frame
DAI and NPY captures. Each saved five RGB, left and right frames, a PNG preview,
complete metadata, and the configured three-second warmup. Native cv-methods
stereo replay generated five 1280 × 800 depth maps and five disparity maps from
each archive; all sampled depth maps had nonzero pixels. The first DAI replay
attempt failed during stream startup, and a fresh attempt succeeded for all
five pairs. No ToF sensor was present.

## Reproduction

Run capture and unit test commands from the capture repository. Run the depth
generation command from cv-methods.

```bash
export DEPTHAI_TELEMETRY=0 DEPTHAI_AUTOCALIBRATION=OFF
conda run -n dai3 python capture_data.py --ip "<camera-address>" \
  --output "<capture-root>" --capture-name "<case>" --num-frames 5 --format dai
conda run -n dai3 python generate.py --method stereo \
  --device-ip "<replay-camera-address>" --capture "<capture-folder>" \
  --timestamp all --output-dir "<depth-output>"
conda run -n dai3 python -m unittest discover -s tests -p test_unified_capture.py
```

Use `--format npy` for NumPy archives, `--raw-tof` for the extra sensor
payload, `--warmup 0` for the warmup control, and `--method neural` for
NeuralDepth.

## Contact-sheet preview update

The saved preview now uses the standalone ToF recorder's renderer: `preview.png`,
two columns, 320 × 200 image areas with 26-pixel labels, aspect-preserving
letterboxing, and percentile-scaled decoded depth. Every image and decoded-depth
stream contributes its first saved frame; raw sensor payloads are omitted.
This changes only preview rendering; the hardware capture and depth-generation
results above refer to the recorded revision, not a new hardware run.

Regenerated contact sheets from all 11 saved captures (both DAI and NPY) and
compared them byte-for-byte with the standalone recorder's renderer: **11/11
passed**. A four-stream ToF/stereo sheet was also visually inspected. Existing
full-resolution previews remain in those historical capture folders.
