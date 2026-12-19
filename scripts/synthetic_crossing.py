"""Original procedural 3D intersection. World units in metres. No external assets."""

import math
import subprocess
from pathlib import Path
import cv2 as cv
import numpy as np

OUT = Path("outputs/E11")
OUT.mkdir(parents=True, exist_ok=True)
W, H = 2560, 1440
eye = np.array([7.0, -24.0, 21.0])
forward = -eye / np.linalg.norm(eye)
right = np.cross(forward, [0, 0, 1])
right /= np.linalg.norm(right)
up = np.cross(right, forward)
matrix = np.stack([right, -up, forward], axis=1)
rng = np.random.default_rng(54)
canvas = np.zeros((H, W, 3), np.uint8)
faces = []


def project(p):
    q = (np.array(p) - eye) @ matrix
    return np.rint(q[:, :2] * 2350 / q[:, 2:] + [W / 2, H / 2]).astype(np.int32)


def color(c, f=1):
    return tuple(min(255, int(n * f)) for n in bytes.fromhex(c)[::-1])


def polygon(p, c, f=1):
    cv.fillConvexPoly(canvas, project(p), color(c, f), cv.LINE_AA)


def rect(x, y, w, d, c, z=0):
    polygon(
        [
            (x + w * i / 2, y + d * j / 2, z)
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ],
        c,
    )


def face(p, c, f=1):
    p = np.array(p)
    faces.append((np.linalg.norm(p.mean(axis=0) - eye), p, c, f))


def flush():
    for _, p, c, f in sorted(faces, key=lambda a: -a[0]):
        polygon(p, c, f)
    faces.clear()


def box(x, y, z, w, d, h, c):
    a = np.array(
        [
            (x + w * i / 2, y + d * j / 2, z)
            for i, j in [(-1, -1), (1, -1), (1, 1), (-1, 1)]
        ]
    )
    b = a + [0, 0, h]
    for i, f in enumerate([0.78, 1, 0.63, 0.59]):
        j = (i + 1) % 4
        face([a[i], a[j], b[j], b[i]], c, f)
    face(b, c, 1.15)


def shadow(points, amount=0.4):
    p = project(points)
    x, y, w, h = cv.boundingRect(p)
    x0, y0 = max(0, x - 10), max(0, y - 10)
    x1, y1 = min(W, x + w + 10), min(H, y + h + 10)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv.fillConvexPoly(m, p - [x0, y0], 255)
    roi = canvas[y0:y1, x0:x1]
    roi[:] = (
        roi * (1 - amount * cv.GaussianBlur(m, (15, 15), 4)[:, :, None] / 255)
    ).astype(np.uint8)


def street():
    canvas[:] = color("626369")
    for i in (-1, 1):
        for j in (-1, 1):
            rect(i * 18.5, j * 18.5, 27, 27, "ece4cf")
            rect(i * 18.6, j * 18.6, 27, 27, "aba79d")
            for u in range(18):
                for v in range(16):
                    rect(
                        i * (5.9 + u * 1.5),
                        j * (5.9 + v * 1.5),
                        1.48,
                        1.48,
                        rng.choice(["c8c4b9", "cfcabd", "cbc6ba"]),
                    )
            rect(i * 18, j * 18, 18, 18, "73815a")
            for k in range(12):
                rect(i * (7 + k * 2.4), j * 2.53, 1.15, 0.10, "e6e3d6")
                rect(i * 2.53, j * (7 + k * 2.4), 0.1, 1.15, "e6e3d6")
        for n in range(2):
            rect(i * 20, (n - 0.5) * 0.24, 22, 0.10, "e5b647")
            rect((n - 0.5) * 0.24, i * 20, 0.10, 22, "e5b647")
        for n in range(15):
            rect(i * 6.5, -4.2 + n * 0.6, 2.1, 0.34, "e4e3d9")
            rect(-4.2 + n * 0.6, i * 6.5, 0.34, 2.1, "e4e3d9")
        rect(i * 8.25, i * 2.55, 0.28, 4.65, "e7e5dc")
        rect(-i * 2.55, i * 8.25, 4.65, 0.28, "e7e5dc")
        rect(i * 20, i * 4.8, 29, 0.12, "e7e5dc")
        rect(i * 4.8, i * 20, 0.12, 29, "e7e5dc")
    noise = rng.normal(0, 5, (H, W, 1)).astype(np.int16)
    canvas[:] = np.clip(canvas + noise, 0, 255)
    for i in (-1, 1):
        for j in (-1, 1):
            for x, y in [(10, 8), (15, 8), (8, 13), (18, 12)]:
                x, y = x * i, y * j
                a = np.arange(24) * math.pi / 12
                shadow(
                    [
                        (x - 1.8 + 2 * math.cos(t), y + 0.8 + 1.7 * math.sin(t), 0)
                        for t in a
                    ]
                )
                box(x, y, 0, 0.32, 0.32, 3.4, "614e39")
                flush()
                for k in range(60):
                    dx, dy = rng.uniform(-1.25, 1.25, 2)
                    z = 3.8 - 0.5 * (dx * dx + dy * dy) + rng.random()
                    col = rng.choice(["526b3f", "425c37", "779449", "607f42", "8ca655"])
                    cv.circle(
                        canvas,
                        tuple(project([[x + dx, y + dy, z]])[0]),
                        int(rng.integers(33, 70)),
                        color(col, 0.85 + dx * 0.12),
                        -1,
                        cv.LINE_AA,
                    )
    for x, y, green in [
        (-5.5, -5.5, True),
        (5.5, 5.5, True),
        (5.5, -5.5, False),
        (-5.5, 5.5, False),
    ]:
        shadow([(x, y, 0), (x + 0.2, y, 0), (x - 2, y + 1, 0), (x - 2.3, y + 1, 0)])
        box(x, y, 0, 0.16, 0.16, 3.5, "444d50")
        box(x, y, 0, 0.36, 0.36, 0.42, "40474b")
        box(x, y, 3.1, 0.58, 0.38, 1.55, "22282b")
        flush()
        for k in range(3):
            pt = tuple(project([[x, y - 0.22, 4.37 - 0.49 * k]])[0])
            cv.circle(canvas, pt, 17, color("101516"), -1, cv.LINE_AA)
            cv.circle(
                canvas,
                pt,
                12,
                color(
                    "23ff85"
                    if green and k == 2
                    else "ff3127"
                    if not green and k == 0
                    else "363d40"
                ),
                -1,
                cv.LINE_AA,
            )


def car(x, y, angle, paint, suv=False, damage=0):
    co, si = math.cos(angle), math.sin(angle)

    def p(a, b, z):
        return [x + a * co - b * si, y + b * co + a * si, z]

    def panel(points, c, f=1):
        face([p(*v) for v in points], c, f)

    def ring(a, b, w, z):
        return [
            p(u, v, z)
            for u, v in [
                (a + 0.16, -w),
                (b - 0.16, -w),
                (b, -w + 0.16),
                (b, w - 0.16),
                (b - 0.16, w),
                (a + 0.16, w),
                (a, w - 0.16),
                (a, -w + 0.16),
            ]
        ]

    def strip(a, b, c):
        for i in range(len(a)):
            j = (i + 1) % len(a)
            face(
                [a[i], a[j], b[j], b[i]],
                c,
                [0.77, 0.85, 0.94, 0.85, 0.72, 0.61, 0.63, 0.67][i],
            )

    h = 1.06 if suv else 0.89
    front = 2.2 - (damage * 0.26 if suv else 0)
    shadow([np.array(q) + [-0.54, 0.25, 0] for q in ring(-2.35, 2.4, 1.11, 0)], 0.45)
    shadow(ring(-2.2, 2.2, 0.94, 0), 0.48)
    for u in [-1.41, 1.41]:
        for sign in [-1, 1]:
            for radius, c in [
                (0.37, "14191c"),
                (0.236, "a2a7aa"),
                (0.15, "4b5156"),
                (0.08, "dce1e3"),
            ]:
                panel(
                    [
                        (
                            u + radius * math.cos(t),
                            sign * (0.945 + 0.03 * (0.4 - radius)),
                            0.37 + radius * math.sin(t),
                        )
                        for t in np.arange(16) * math.pi / 8
                    ],
                    c,
                )
            flush()
    base = ring(-2.2, front, 0.9, 0.32)
    belt = ring(-2.24, front, 0.94, h - 0.14)
    top = ring(-2.12, front - 0.08, 0.89, h)
    strip(base, belt, paint)
    strip(belt, top, paint)
    flush()
    face(top, paint, 1.07)
    flush()
    for s in [-1, 1]:
        panel(
            [
                (front + 0.01, s * a, z)
                for a, z in [
                    (0.39, h - 0.33),
                    (0.79, h - 0.33),
                    (0.79, h - 0.14),
                    (0.39, h - 0.14),
                ]
            ],
            "fff6d4",
        )
        panel(
            [
                (-2.25, s * a, z)
                for a, z in [
                    (0.32, h - 0.36),
                    (0.77, h - 0.36),
                    (0.77, h - 0.13),
                    (0.32, h - 0.13),
                ]
            ],
            "c62a22",
        )
        for a in [-1, 0.12]:
            panel(
                [
                    (a + u, s * 0.95, h + v)
                    for u, v in [(0, -0.32), (0.2, -0.32), (0.2, -0.27), (0, -0.27)]
                ],
                "414951",
            )
    panel(
        [
            (front + 0.01, a, z)
            for a, z in [
                (-0.39, 0.43),
                (0.39, 0.43),
                (0.39, h - 0.12),
                (-0.39, h - 0.12),
            ]
        ],
        "242a2e",
    )
    flush()
    roof = ring(-1.48 if suv else -1.12, 0.54, 0.71, h + 0.59)
    windows = ring(-1.86 if suv else -1.6, 1.27, 0.83, h + 0.01)
    strip(windows, roof, "394e60")
    flush()
    for s in [-1, 1]:
        panel(
            [
                (-0.48, s * 0.84, h),
                (-0.35, s * 0.84, h),
                (-0.35, s * 0.72, h + 0.59),
                (-0.48, s * 0.72, h + 0.59),
            ],
            "151b22",
        )
        panel(
            [
                (1, s * 0.86, h),
                (1.16, s * 1.07, h + 0.08),
                (0.92, s * 1.09, h + 0.16),
                (0.86, s * 0.86, h + 0.15),
            ],
            paint,
        )
    flush()
    face(roof, paint, 1.09)
    flush()


def travel(t, duration):
    return max(0, 1 - min(1, t / duration)) ** 2


def frame(t):
    canvas[:] = background
    u = t - 4
    if u < 0:
        car(2.55 + 10 * u, -1.6, 0, "e5e7ea")
        car(1.65, -4.74 + 11 * u, math.pi / 2, "bd3026", True)
    else:
        m = 1 - travel(u, 1.65)
        n = 1 - travel(u, 1.38)
        car(2.55 + 5.3 * m, -1.6 + 4.6 * m, -0.65 * m, "e5e7ea")
        car(
            1.65 + 1.9 * n,
            -4.74 + 3.5 * n,
            math.pi / 2 - 0.18 * n,
            "bd3026",
            True,
            min(1, u * 7),
        )
    return cv.resize(canvas, (1280, 720), interpolation=cv.INTER_AREA)


if __name__ == "__main__":
    street()
    background = canvas.copy()
    pipe = subprocess.Popen(
        [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            "1280x720",
            "-r",
            "25",
            "-i",
            "-",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "17",
            "-movflags",
            "+faststart",
            str(OUT / "cruce.mp4"),
        ],
        stdin=subprocess.PIPE,
    )
    for i in range(200):
        im = frame(i / 25)
        if i in [88, 100, 140]:
            cv.imwrite(str(OUT / f"frame_{i}.jpg"), im)
        pipe.stdin.write(im.tobytes())
    pipe.stdin.close()
    if pipe.wait():
        raise RuntimeError("ffmpeg failed")
