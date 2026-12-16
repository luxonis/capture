# OAK capture tools

## Unified camera capture

```bash
conda run -n dai3 python capture_data.py --ip DEVICE_IP --num-frames 20
conda run -n dai3 python capture_data.py --num-frames 20 --format npy --preview
```

Omit `--ip` to let DepthAI discover the device. The script detects connected camera
sensors and uses the calibration's stereo socket assignments to name left and right.
On RVC2 ToF devices, `tof_depth_raw` contains depth before host filtering, and
`tof_depth` contains filtered depth. The RVC2 depth streams are paired by their
original timestamp. On RVC4 ToF devices, `tof_depth` contains the device's
decoded depth. These streams use the ToF sensor's output grid.

`--raw-tof` also requests sensor packets in `tof_raw`. This is a separate stream
from decoded depth and can increase link and disk bandwidth substantially.
At 10 FPS, a 1344 × 7244 16-bit stream alone represents about 195 MB/s before
transport overhead. Lower `--fps` only within the sensor's supported range.
For RVC4 raw-ToF capture, the recorder assigns dedicated processing paths to
ToF and the stereo cameras so all streams can run together. Other capture modes
retain automatic routing. The tested RVC4 Lite ToF rejects rates below 10 FPS;
saved frames may still have gaps when transport cannot keep up.
SDK and firmware support for sensor packets varies, so the script reports a
timeout if the requested stream doesn't arrive.

Each stream starts saving automatically after a three-second exposure and
autofocus warmup measured from its first frame. Use `--warmup` and `--fps` to
change the warmup and requested camera rate. `--preview` opens live windows
and Q interrupts capture. Headless capture is the default and can also be
selected with `--no-streams`.

Every successful capture has exactly `--num-frames` files per detected stream.
The left and right cameras are paired by DepthAI Sync. Each pair shares the left
device timestamp in milliseconds as its filename suffix so the depth tools can
open the pair. Each frame's original device timestamp and sequence number
are retained in metadata. RGB and ToF are collected independently of stereo.
The session folder contains `preview.png`, a two-column contact sheet matching the
standalone ToF recorder (labeled 320 × 200 thumbnails of the first saved image
and decoded-depth frames; raw payloads omitted), device EEPROM calibration in
`calib.json`, and output intrinsics and geometry for each imaging stream in
`metadata.json`. By default each frame is stored as a native DepthAI `.dai` file. With `--format npy`, color is stored as BGR,
decoded depth as its numeric array, and raw ToF sensor data as a byte array.
Use a recent DepthAI 3 build with `ImgFrame.save` for `.dai` and host
`ImageFilters` for the RVC2 ToF depth pair.

To generate depth from the saved stereo pairs, run this from the cv-methods
checkout with a compatible replay device.

```bash
conda run -n dai3 python generate.py --method stereo --device-ip DEVICE_IP \
  --capture CAPTURE_FOLDER --timestamp all --output-dir RUN_FOLDER
```

## Legacy stereo capture

DepthAI capture script for stereo (and optionally RGB/depth) streams from OAK devices. Saves each frame as a `.dai` file (native `ImgFrame` serialization) with timestamps and optional calibration/metadata.

## Requirements

- DepthAI-compatible device (OAK camera) connected via USB or network
- Python 3.9+

## Setup

### Create Virtual Environment

**Option 1: Using Conda**

```bash
conda create -n capture python=3.11
conda activate capture
```

**Option 2: Using Python venv**

```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

### Install Requirements

```bash
pip install -r requirements.txt
```

## Usage

```bash
python capture_data_stereo.py [OPTIONS]
```

**Options**

| Option | Description |
|--------|-------------|
| `--output` | Custom output root folder (default: `output` next to the script) |
| `--capture-name` | Name for the capture (included in folder name and metadata) |
| `--ip` | Device IP for network connection (omit for USB) |
| `--autostart` | Start capturing after N seconds (`-1` = disabled, default) |
| `--autostart_time` | Start at a fixed datetime (e.g. from cron) |
| `--autostart_end` | Stop at a fixed datetime |
| `--no-streams` | Do not show stream windows; use control window for S/Q (faster capture) |

Captures are saved under the output folder in subfolders named by device, optional capture name, and timestamp (e.g. `output/OAK-D_abc123_myrun_20250211120000/`). Each stream gets its own subfolder with one `{stream}_{timestamp_ms}.dai` file per frame. Calibration and metadata are written in the capture folder, along with `preview_left.png` — the first left frame of the capture, saved as a quick visual check.

## Settings

Capture settings are embedded directly in `capture_data_stereo.py` as module-level globals (`IR`, `IR_VALUE`, `FLOOD_LIGHT`, `FLOOD_LIGHT_INTENSITY`, `STEREO_RESOLUTION`, `RGB_RESOLUTION`, `FPS`, `NUM_CAPTURES`); edit the script directly to change them. They're recorded in each capture's `metadata.json`.

- **NUM_CAPTURES**: Max frames per stream (`20`, or `float('inf')` for unlimited).
- **STEREO_RESOLUTION** / **RGB_RESOLUTION**: `{"x": width, "y": height}`.
- **IR** / **IR_VALUE**: IR laser dot projector (0–1).
- **FLOOD_LIGHT** / **FLOOD_LIGHT_INTENSITY**: IR flood light.
- **FPS**: Target FPS.

Which streams are captured (`OUTPUT_SETTINGS` in `pipeline.py`), mono camera tuning (`MONO_SETTINGS`/`EXPOSURE_SETTINGS` in `utils.py`), and stereo depth tuning (`EXTENDED_DISPARITY` in `stereo.py`) are hardcoded pipeline configuration rather than user-facing settings — edit those files directly if you need different streams or stereo tuning. The old `capture_settings.json` file has been removed.

## Higher FPS (disable stream display)

To reduce overhead and achieve higher capture FPS, disable the live stream windows and use only the small control window:

```bash
python capture_data_stereo.py --no-streams
```


## Controls

- **s**: Start or stop capture
- **q**: Quit
