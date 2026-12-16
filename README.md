# OAK capture tools

Capture all available camera sensors with one command: stereo, RGB, and ToF.

## Setup

Use Python 3.9+ with DepthAI 3.12.1 or newer.

```bash
python -m pip install -r requirements.txt
```

## Capture

```bash
python capture_data.py --ip DEVICE_IP
```

Omit `--ip` for automatic discovery, including USB devices. By default, capture
saves 20 frames per stream in `.dai` format after a 3-second warmup. The IR dot
projector runs at maximum brightness on devices with IR drivers.

| Option | Default | Purpose |
|---|---|---|
| `--ip` | Auto-discover | Select a network camera |
| `--num-frames` | `20` | Frames per stream |
| `--format` | `dai` | Save `dai` or `npy` files |
| `--warmup` | `3` | Exposure and autofocus settling time in seconds |
| `--fps` | `10` | Requested sensor frame rate |
| `--output` | `output` beside the script | Output directory |
| `--capture-name` | Empty | Add a name to the capture folder |
| `--preview` | Off | Show live previews; press Q to stop |
| `--raw-tof` | Off | Also save raw ToF sensor packets; requires high bandwidth |
| `--tof-profile` | `mid` | ToF range: `low`, `mid`, or `high` |
| `--timeout` | `15` | Stream timeout in seconds |

Each capture contains per-stream frames, `preview.png`, calibration in
`calib.json`, and `metadata.json` with device identity, OS/DepthAI versions,
settings, and frame timestamps. Stereo frames are paired for depth processing.
ToF captures include decoded depth and, on RVC2, depth before host filtering.
Raw ToF capture can produce frame gaps when bandwidth is insufficient.

The previous recorder remains available as `capture_data_stereo.py`.
