#!/usr/bin/env python3
"""Capture per-frame archives from the sensors on a connected OAK device."""

import argparse
from datetime import datetime, timedelta
import json
from pathlib import Path
import time

import cv2
import depthai as dai
import numpy as np

from capture_preview import CapturePreview


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ip", help="Device IP. Otherwise use DepthAI auto-discovery.")
    parser.add_argument("--output", type=Path, default=Path(__file__).resolve().parent / "output")
    parser.add_argument("--capture-name", default="")
    parser.add_argument("--num-frames", type=int, default=20, help="Frames to save per stream")
    parser.add_argument("--format", choices=("dai", "npy"), default="dai")
    parser.add_argument("--fps", type=float, default=10)
    parser.add_argument("--warmup", type=float, default=3, help="Seconds to settle exposure and focus")
    parser.add_argument("--timeout", type=float, default=15, help="Seconds to wait for each stream")
    parser.add_argument("--tof-profile", choices=("low", "mid", "high"), default="mid")
    parser.add_argument("--raw-tof", action="store_true", help="Also request raw ToF sensor payloads")
    parser.add_argument("--preview", "--show-streams", dest="preview", action="store_true")
    parser.add_argument("--no-streams", dest="preview", action="store_false")
    parser.set_defaults(preview=False)
    args = parser.parse_args()
    if not (args.num_frames > 0 and args.fps > 0 and args.warmup >= 0 and args.timeout > 0):
        parser.error("Frame count, FPS and timeout must be positive, and warmup must be nonnegative")
    if any(not np.isfinite(value) for value in (args.fps, args.warmup, args.timeout)):
        parser.error("FPS, warmup and timeout must be finite")
    if Path(args.capture_name).name != args.capture_name and args.capture_name:
        parser.error("Capture name must be a single filename component")
    return args


def build_streams(pipeline, device, calibration, args):
    sockets = dai.CameraBoardSocket
    left = calibration.getStereoLeftCameraId()
    right = calibration.getStereoRightCameraId()
    roles = {
        left if left != sockets.AUTO else sockets.CAM_B: "left",
        right if right != sockets.AUTO else sockets.CAM_C: "right",
    }
    platform = device.getPlatform()
    is_rvc2 = platform == dai.Platform.RVC2
    features = device.getConnectedCameraFeatures()
    route_raw_tof = args.raw_tof and platform == dai.Platform.RVC4 and any(
        dai.CameraSensorType.TOF in feature.supportedTypes for feature in features
    )
    streams = {}
    tof_found = False

    def add(name, output, feature, kind):
        if name in streams:
            name = f"{name}_{feature.socket.name.lower()}"
        streams[name] = (
            output,
            {"socket": feature.socket.name, "sensor": feature.sensorName, "kind": kind},
        )

    for feature in features:
        socket = feature.socket
        if dai.CameraSensorType.TOF in feature.supportedTypes:
            tof_found = True
            profile = getattr(dai.ToFConfig.Profile, f"{args.tof_profile.upper()}_RANGE")
            tof = pipeline.create(dai.node.ToF).build(socket, profile, args.fps)
            if is_rvc2:
                if tof.imageFiltersNode is None:
                    raise RuntimeError("RVC2 ToF requires a DepthAI build with host ImageFilters")
                add("tof_depth_raw", tof.rawDepth, feature, "depth")
            add("tof_depth", tof.depth, feature, "depth")
            if args.raw_tof:
                raw = tof.raw
                if not is_rvc2:
                    camera = next((node for node in tof.getAllNodes()
                                   if isinstance(node, dai.node.Camera)), None)
                    if camera is None:
                        raise RuntimeError("This DepthAI build does not expose the RVC4 ToF camera")
                    if route_raw_tof:
                        camera.initialControl.setMisc("beta-full-ife", "0")
                    raw = camera.raw
                add("tof_raw", raw, feature, "raw")
            continue

        color = dai.CameraSensorType.COLOR in feature.supportedTypes
        role = roles.get(socket, "rgb" if color else socket.name.lower())
        camera = pipeline.create(dai.node.Camera).build(socket)
        if route_raw_tof and role in ("left", "right"):
            camera.initialControl.setMisc("beta-full-ife", "2" if role == "left" else "1")
        if feature.hasAutofocus:
            camera.initialControl.setAutoFocusMode(dai.CameraControl.AutoFocusMode.CONTINUOUS_VIDEO)
        frame_type = dai.ImgFrame.Type.NV12 if color else dai.ImgFrame.Type.GRAY8
        if role in ("left", "right"):
            size = (min(feature.width, 1280), min(feature.height, 800))
        else:
            size = (min(feature.width, 1280), min(feature.height, 720))
        if min(size) > 0:
            output = camera.requestOutput(
                size, frame_type, dai.ImgResizeMode.STRETCH, fps=args.fps, enableUndistortion=False
            )
        else:
            output = camera.requestFullResolutionOutput(frame_type, fps=args.fps)
        add(role, output, feature, "image")

    if args.raw_tof and not tof_found:
        raise RuntimeError("--raw-tof requires a connected ToF sensor")
    if not streams:
        raise RuntimeError("No camera sensors detected")
    return streams


def display_frame(frame, kind):
    if kind == "depth":
        return dai.utility.colorizeDepthFrame(frame, 100, 7000).getCvFrame()
    return frame.getCvFrame()


def save_frame(frame, path, kind, fmt):
    if fmt == "dai":
        frame.save(str(path))
    else:
        if kind == "raw":
            array = frame.getData()
        else:
            array = frame.getCvFrame() if kind == "image" else frame.getFrame()
        np.save(path, array, allow_pickle=False)


def build_queues(pipeline, streams, fps):
    outputs = {name: output for name, (output, _) in streams.items()}
    synchronized = {}

    def pair(names, threshold, host):
        sync = pipeline.create(dai.node.Sync)
        sync.setRunOnHost(host)
        sync.setSyncThreshold(threshold)
        for name in names:
            outputs.pop(name).link(sync.inputs[name])
        synchronized[names] = sync.out.createOutputQueue(maxSize=4, blocking=False)

    if "left" in outputs and "right" in outputs:
        pair(("left", "right"), timedelta(seconds=min(0.010, 1 / (3 * fps))), host=False)

    for name in streams:
        if name.startswith("tof_depth_raw"):
            filtered = name.replace("tof_depth_raw", "tof_depth", 1)
            pair((name, filtered), timedelta(microseconds=1), host=True)
    return {
        **synchronized,
        **{(name,): output.createOutputQueue(maxSize=4, blocking=False)
           for name, output in outputs.items()},
    }


def capture(pipeline, queues, descriptions, folder, args, counts):
    deadlines = dict.fromkeys(queues, time.monotonic() + args.timeout)
    frame_cutoffs = {}
    first_frames = {}
    saved_timestamps = {name: set() for name in queues}
    while any(count < args.num_frames for count in counts.values()):
        if not pipeline.isRunning():
            raise RuntimeError("Pipeline stopped before all streams finished")
        received = False
        for names, queue in queues.items():
            first = names[0]
            if counts[first] == args.num_frames:
                continue
            message = queue.tryGet()
            now = time.monotonic()
            if now >= deadlines[names]:
                raise RuntimeError(
                    f"Timed out waiting for {', '.join(names)} ({counts[first]}/{args.num_frames})"
                )
            if message is None:
                continue
            received = True
            frames = {first: message} if len(names) == 1 else {name: message[name] for name in names}
            timestamp = round(frames[first].getTimestampDevice().total_seconds() * 1_000)
            oldest = min(frame.getTimestamp() for frame in frames.values())
            if names not in frame_cutoffs:
                frame_cutoffs[names] = oldest + timedelta(seconds=args.warmup)
                deadlines[names] = now + args.warmup + args.timeout
            fresh = oldest >= frame_cutoffs[names]
            save = fresh and timestamp not in saved_timestamps[names]
            for name, frame in frames.items():
                description = descriptions[name]
                kind = description["kind"]
                if save:
                    save_frame(frame, folder / name / f"{name}_{timestamp}.{args.format}", kind, args.format)
                    if counts[name] == 0:
                        description.update(
                            width=frame.getWidth(), height=frame.getHeight(),
                            frame_type=frame.getType().name, stride=frame.getStride(),
                        )
                        if kind == "image":
                            geometry = frame.getTransformation()
                            description.update(
                                intrinsics=geometry.getIntrinsicMatrix(),
                                source_size=geometry.getSourceSize(),
                                transform=geometry.getTransformationMatrix(),
                            )
                        if kind == "depth":
                            description["unit"] = "mm"
                    description["lens_positions"].append(frame.getLensPosition())
                    description["sequence_numbers"].append(frame.getSequenceNum())
                    description["device_timestamps_us"].append(round(frame.getTimestampDevice().total_seconds() * 1_000_000))
                    counts[name] += 1
                    if kind != "raw" and name not in first_frames:
                        first_frames[name] = frame
                if args.preview and kind != "raw":
                    cv2.imshow(name, display_frame(frame, kind))
            if save:
                saved_timestamps[names].add(timestamp)
                deadlines[names] = now + args.timeout
        if args.preview and cv2.waitKey(1) & 0xFF == ord("q"):
            raise KeyboardInterrupt
        if not received:
            time.sleep(0.002)
    return first_frames


def main():
    args = parse_args()
    if args.format == "dai" and not hasattr(dai.ImgFrame, "save"):
        raise RuntimeError("This DepthAI build lacks ImgFrame.save. Use a newer build or --format npy.")
    with dai.Device(args.ip) if args.ip else dai.Device() as device:
        calibration = device.readCalibration()
        try:
            os_version = device.getOSVersion() or None
        except (AttributeError, RuntimeError):
            os_version = None
        with dai.Pipeline(device) as pipeline:
            streams = build_streams(pipeline, device, calibration, args)
            queues = build_queues(pipeline, streams, args.fps)
            descriptions = {
                name: dict(info, device_timestamps_us=[], sequence_numbers=[], lens_positions=[])
                for name, (_, info) in streams.items()
            }
            date = datetime.now().strftime("%Y%m%d%H%M%S%f")
            model = device.getDeviceName()
            mxid = device.getDeviceId()
            folder = args.output / "_".join(filter(None, (model, mxid, args.capture_name, date)))
            folder.mkdir(parents=True)
            calibration.eepromToJsonFile(str(folder / "calib.json"))
            for name in streams:
                (folder / name).mkdir()
            counts = dict.fromkeys(streams, 0)
            metadata = {
                "model_name": model,
                "mxId": mxid,
                "platform": device.getPlatform().name,
                "os_version": os_version,
                "dai_version": dai.__version__,
                "capture_name": args.capture_name,
                "date": date,
                "format": args.format,
                "fps": args.fps,
                "tof_profile": args.tof_profile,
                "raw_tof": args.raw_tof,
                "warmup_seconds": args.warmup,
                "ir_dot_projector_intensity": None,
                "num_frames": args.num_frames,
                "streams": descriptions,
                "frame_counts": counts,
                "filename_timestamp": "device clock in milliseconds, using left timestamp for stereo pairs",
                "complete": False,
            }
            print(f"Saving {', '.join(streams)} to {folder}", flush=True)
            try:
                pipeline.start()
                if device.getIrDrivers():
                    if not device.setIrLaserDotProjectorIntensity(1.0):
                        raise RuntimeError("Could not enable the IR dot projector at maximum brightness")
                    metadata["ir_dot_projector_intensity"] = 1.0
                frames = capture(pipeline, queues, descriptions, folder, args, counts)
                preview = CapturePreview(streams)
                for name, frame in frames.items():
                    preview.add(name, frame)
                if preview.write(folder) is None:
                    raise RuntimeError("Could not write capture preview")
                metadata["complete"] = True
            finally:
                (folder / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
                if args.preview:
                    cv2.destroyAllWindows()
            print(f"Saved {args.num_frames} frames per stream to {folder}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        raise SystemExit("Capture interrupted")
    except RuntimeError as error:
        raise SystemExit(str(error))
