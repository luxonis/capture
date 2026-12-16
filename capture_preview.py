from pathlib import Path
import struct
import zlib

import numpy as np

FONT = {
 'A':'01110 10001 10001 11111 10001 10001 10001',
 'B':'11110 10001 10001 11110 10001 10001 11110',
 'D':'11110 10001 10001 10001 10001 10001 11110',
 'E':'11111 10000 10000 11110 10000 10000 11111',
 'F':'11111 10000 10000 11110 10000 10000 10000',
 'G':'01110 10001 10000 10111 10001 10001 01110',
 'H':'10001 10001 10001 11111 10001 10001 10001',
 'I':'11111 00100 00100 00100 00100 00100 11111',
 'L':'10000 10000 10000 10000 10000 10000 11111',
 'O':'01110 10001 10001 10001 10001 10001 01110',
 'P':'11110 10001 10001 11110 10000 10000 10000',
 'R':'11110 10001 10001 11110 10100 10010 10001',
 'T':'11111 00100 00100 00100 00100 00100 00100',
 'W':'10001 10001 10001 10101 10101 10101 01010',
}
WIDTH, HEIGHT, LABEL = 320, 200, 26


def thumbnail(frame, name):
    frame_pixels = frame.getCvFrame()
    height, width = frame_pixels.shape[:2]
    scale = min(WIDTH / width, HEIGHT / height, 1)
    w, h = max(1, round(width * scale)), max(1, round(height * scale))
    rows = np.linspace(0, height - 1, h).astype(int)
    cols = np.linspace(0, width - 1, w).astype(int)
    sampled_pixels = frame_pixels[rows[:, None], cols]
    if sampled_pixels.ndim == 3:
        bgr_pixels = sampled_pixels[:, :, :3]
        preview_rgb = bgr_pixels[:, :, ::-1].astype(np.uint8)
    elif sampled_pixels.dtype == np.uint8:
        preview_rgb = np.repeat(sampled_pixels[:, :, None], 3, axis=2)
    else:
        valid = sampled_pixels > 0
        values = sampled_pixels[valid]
        lo, hi = np.percentile(values, (2, 98)) if values.size else (0, 1)
        normalized = np.clip((sampled_pixels.astype(np.float32) - lo) / max(float(hi - lo), 1), 0, 1)
        if name == 'tof_depth':
            preview_rgb = (np.stack([np.clip(1.5 - np.abs(4 * normalized - offset), 0, 1)
                             for offset in (3, 2, 1)], axis=2) * 255).astype(np.uint8)
            preview_rgb[~valid] = 0
        else:
            preview_rgb = np.repeat((normalized * 255).astype(np.uint8)[:, :, None], 3, axis=2)
    tile = np.full((HEIGHT + LABEL, WIDTH, 3), (17, 24, 33), dtype=np.uint8)
    y, x = LABEL + (HEIGHT - h) // 2, (WIDTH - w) // 2
    tile[y:y+h, x:x+w] = preview_rgb
    for index, char in enumerate(name.replace('_', ' ').upper()):
        pattern = FONT.get(char)
        if not pattern:
            continue
        for row, line in enumerate(pattern.split()):
            for col, bit in enumerate(line):
                if bit == '1':
                    yy, xx = 6 + row * 2, 8 + index * 12 + col * 2
                    tile[yy:yy+2, xx:xx+2] = (220, 230, 240)
    return tile


def write_png(path, rgb):
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data) & 0xffffffff)
    height, width = rgb.shape[:2]
    raw = b''.join(b'\0' + row.tobytes() for row in rgb)
    png = (b'\x89PNG\r\n\x1a\n' + chunk(b'IHDR', struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0))
           + chunk(b'IDAT', zlib.compress(raw, 6)) + chunk(b'IEND', b''))
    path = Path(path)
    temporary = path.with_suffix('.png.tmp')
    try:
        temporary.write_bytes(png)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


class CapturePreview:
    def __init__(self, streams):
        self.streams = list(streams)
        self.tiles = {}
        self.attempted = set()

    def add(self, name, frame):
        if name in self.attempted:
            return
        self.attempted.add(name)
        try:
            self.tiles[name] = thumbnail(frame, name)
        except Exception as exc:
            print(f'[PreviewPNG] Could not render {name}: {exc}', flush=True)

    def write(self, directory):
        tiles = [self.tiles[name] for name in self.streams if name in self.tiles]
        if not tiles:
            return None
        columns = min(2, len(tiles))
        rows = (len(tiles) + columns - 1) // columns
        canvas = np.full((rows * (HEIGHT + LABEL), columns * WIDTH, 3), (17, 24, 33), dtype=np.uint8)
        for i, tile in enumerate(tiles):
            y, x = (i // columns) * (HEIGHT + LABEL), (i % columns) * WIDTH
            canvas[y:y+HEIGHT+LABEL, x:x+WIDTH] = tile
        path = Path(directory) / 'preview.png'
        try:
            write_png(path, canvas)
            print(f'[PreviewPNG] Saved {path}', flush=True)
            return path
        except OSError as exc:
            print(f'[PreviewPNG] Could not save preview: {exc}', flush=True)
            return None
