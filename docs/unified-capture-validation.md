# Unified capture hardware validation

Tested on 2026-12-16 with DepthAI 3.12.1. Recorder source commit
`b45e0f9`, `capture_data.py` SHA-256
`b0d966ef0ed895924d9e27bb8d9b057317a1fabafa52c52121c91bbca563da6f`.
Depth generation used cv-methods commit `e309713d622454ee79c864e565fea9b03c5cb415`.

## Capture and replay

| Device name | OS version | Capture result | Depth generation result |
| --- | --- | --- | --- |
| RVC2 OAK-TOF | Not applicable | PASS: DAI, NPY, DAI with raw ToF | PASS: stereo on RVC4 for all three variants and on RVC2 for NPY and DAI with raw ToF |
| RVC2 OAK-D-SR-POE | Not applicable | PASS: DAI; raw retest blocked by SDK discovery | PASS: stereo on RVC4 |
| RVC4 OAK-4-LITE-W-POE | 1.47.0 | PASS: DAI, NPY | PASS: stereo and neural for both formats |
| RVC4 OAK-4-D-W | 1.44.0 | PASS: DAI | PASS: stereo and neural |
| RVC4 OAK4-D-PRO-W | 1.49.1 | PASS: DAI | PASS: stereo and neural |
| RVC4 OAK4-S | 1.48.0 | PASS: NPY, including a zero-warmup control | Not applicable: single RGB stream |
| RVC4 OAK-4-FFC-AMAZON-SKU-E | 1.50.0 | PASS: NPY | Not applicable: single monochrome stream |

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
replay also encountered intermittent SDK device discovery failures. RVC4
stereo replay succeeded for every saved capture containing a stereo pair.

## Coverage limits

The USB-connected Myriad X was visible to the remote host. The SDK reported
insufficient USB permissions under the user account, and the host required
interactive sudo authentication. Other known RVC4 ToF cameras were either
already in use or absent from SDK discovery, so the RVC4 ToF paths and their
payload throughput remain unverified. A requested additional stereo endpoint
was absent from SDK discovery and could not be identified for safe capture.
The audit checked saved PNG previews. Live display was outside this headless run.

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
NeuralDepth. The five focused recorder tests passed.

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
