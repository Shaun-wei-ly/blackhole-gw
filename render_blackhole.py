#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
render_blackhole.py — 黑洞吸食 + 引力波（按任务书重做）

任务书的四条硬约束：
  1. 橙色只属于物质/耀发；引力波是中性、透明的空间透镜效应，不是发光环
  2. 引力波必须靠「背景星云/星场被扭曲」显影 —— 所以背景必须亮到看得见弯曲
  3. 黑洞阴影本体发生形变（圆 → 扁/月牙 → 阻尼振动 → 恢复），光子环贴着阴影边界走
  4. 恒星被拉成连续渐细的潮汐流，绕到背面被遮挡，靠近视界变暗消失

渲染顺序：
  背景（星云 + 三层星场）
    → 透镜位移（静态透镜 + 引力波波包）
    → 吸积盘（薄环）
    → 潮汐流（会被后面的黑洞阴影遮挡）
    → 黑洞阴影（可变形的 SDF）+ 光子环
    → 吞噬耀发
    → 后期（bloom / tonemap / 颗粒 / 暗角）

用法：
  python render_blackhole.py --still 4.6
  python render_blackhole.py --video
"""
import argparse
import os
import time

import cv2
import numpy as np
from PIL import Image, ImageDraw

try:
    from scipy.ndimage import map_coordinates, gaussian_filter
    HAS_SCIPY = True
except Exception:
    HAS_SCIPY = False

FPS = 24
DUR = 10.0

# ----------------------------------------------------------------- 参数

P = dict(
    W=960, H=540,
    # 黑洞
    bx=0.50, by=0.515, rs=0.047,           # 阴影半径（相对短边）→ 直径 ≈ 9.4% 宽
    ring_gain=1.00,                        # 光子环
    # 吸积盘
    disk_in=3.30, disk_out=11.0,           # 以 rs 为单位（外径≈画面 57% 宽）
    disk_tilt=0.165,                       # 椭圆短轴/长轴
    disk_gain=1.00,
    # 透镜
    lens_k=1.0, lens_max=0.9,     # 位移 = lens_k * rs_px² / r_px（像素单位）
    # 引力波
    gw_start=4.45, gw_speed=0.150, gw_width=0.052,
    gw_amp=0.26, gw_decay=0.40, gw_k=30.0,
    # 吞噬
    t_plunge=4.05, t_flash=4.25, flash_dur=0.75,
    t_deform=4.15, deform_amp=0.42, deform_tau=0.85, deform_w=9.0,
    # 后期
    bloom=0.50, exposure=1.02, gamma=0.97,
    grain=0.011, vignette=0.40,
)


# ----------------------------------------------------------------- 工具

def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a + 1e-9), 0, 1)
    return t * t * (3 - 2 * t)


def ease_in_out(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def value_noise(H, W, freq, seed):
    rng = np.random.default_rng(seed)
    gh = max(2, int(freq)); gw = max(2, int(freq * W / H))
    g = rng.random((gh, gw)).astype(np.float32)
    ys = np.linspace(0, gh - 1, H).astype(np.float32)
    xs = np.linspace(0, gw - 1, W).astype(np.float32)
    y0 = np.floor(ys).astype(int); x0 = np.floor(xs).astype(int)
    y1 = np.clip(y0 + 1, 0, gh - 1); x1 = np.clip(x0 + 1, 0, gw - 1)
    fy = (ys - y0)[:, None]; fx = (xs - x0)[None, :]
    fy = fy * fy * (3 - 2 * fy); fx = fx * fx * (3 - 2 * fx)
    a = g[np.ix_(y0, x0)]; b = g[np.ix_(y0, x1)]
    c = g[np.ix_(y1, x0)]; d = g[np.ix_(y1, x1)]
    return (a * (1 - fx) + b * fx) * (1 - fy) + (c * (1 - fx) + d * fx) * fy


def fbm(H, W, octaves=5, base=4, seed=1, pers=0.55):
    out = np.zeros((H, W), np.float32); amp = 1.0; freq = base; norm = 0.0
    for i in range(octaves):
        out += amp * value_noise(H, W, int(freq), seed + i * 17)
        norm += amp; amp *= pers; freq *= 2.1
    return out / norm


# ----------------------------------------------------------------- 背景

def build_background(W, H, seed=11):
    """深蓝黑 + 青色星云 + 三层星场（必须能被透镜扭曲看出来）"""
    # 星云
    n1 = fbm(H, W, octaves=6, base=2, seed=seed, pers=0.6)
    n2 = fbm(H, W, octaves=4, base=5, seed=seed + 31, pers=0.5)
    neb = 0.66 * n1 + 0.34 * n2
    neb = (neb - neb.min()) / np.ptp(neb) + 1e-6
    neb = neb ** 2.6                       # 亮部更集中，避免整片雾
    # 斜向大尺度亮带（模拟银河）
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u, v = xx / W, yy / H
    band = np.exp(-((v - 0.18 - 0.34 * u) ** 2) / (2 * 0.15 ** 2))
    band2 = np.exp(-((v - 0.62 + 0.22 * u) ** 2) / (2 * 0.22 ** 2)) * 0.45
    neb = neb * (0.28 + 0.70 * band + 0.34 * band2) + 0.26 * band + 0.07 * band2
    # 尘埃暗带
    dust = np.exp(-((v - 0.34 - 0.30 * u) ** 2) / (2 * 0.045 ** 2))
    neb = neb * (1 - 0.55 * dust)

    rgb = np.zeros((H, W, 3), np.float32)
    rgb[..., 0] = 0.012 + 0.26 * neb ** 1.35
    rgb[..., 1] = 0.022 + 0.44 * neb ** 1.35
    rgb[..., 2] = 0.045 + 0.66 * neb ** 1.35
    # 大尺度明暗
    rgb *= (0.16 + 0.66 * (0.55 + 0.45 * np.sin(2.2 * u + 0.8)))[..., None]

    # ---- 三层星场
    rng = np.random.default_rng(seed + 7)
    def stars(count, bright, size_px, blur):
        layer = np.zeros((H, W), np.float32)
        for _ in range(count):
            x = rng.integers(size_px, W - size_px)
            y = rng.integers(size_px, H - size_px)
            b = (rng.random() ** 2.6) * bright
            layer[y, x] += b
        if blur > 0 and HAS_SCIPY:
            layer = gaussian_filter(layer, blur)
        return layer

    far = stars(int(W * H / 900), 0.55, 2, 0.55)     # 极细远星
    mid = stars(int(W * H / 2600), 1.15, 3, 0.9)     # 中景
    near = stars(int(W * H / 9000), 2.30, 6, 1.7)    # 近景亮星
    for l in (far, mid, near):
        rgb += l[..., None] * np.array([0.92, 0.96, 1.0], np.float32)

    # 少量亮星带光晕
    bright_stars = []
    for _ in range(9):
        x = rng.integers(40, W - 40); y = rng.integers(30, H - 30)
        amp = 2.2 + rng.random() * 1.8
        bright_stars.append((int(x), int(y), float(amp)))
        yy2, xx2 = np.mgrid[-7:8, -7:8]
        psf = np.exp(-(xx2 ** 2 + yy2 ** 2) / 6.5) * amp
        sl = rgb[y - 7:y + 8, x - 7:x + 8]
        sl += psf[..., None] * np.array([0.95, 0.98, 1.0], np.float32)

    return np.clip(rgb, 0, 6).astype(np.float32), bright_stars


# ----------------------------------------------------------------- 位移场

def wave_radius(t):
    if t < P["gw_start"]:
        return -1.0
    return P["gw_speed"] * (t - P["gw_start"]) + 0.03


def displacement(W, H, t):
    """返回以像素为单位的 (dx, dy)，以及半径场"""
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (xx / W - P["bx"]) * aspect
    y = (yy / H - P["by"])
    r = np.sqrt(x * x + y * y) + 1e-5
    ux, uy = x / r, y / r
    rs = P["rs"]
    scale = min(W, H)

    # 静态透镜：位移(像素) = k · rs_px² / r_px
    rs_px = rs * scale
    r_px = np.maximum(r * scale, 0.85 * rs_px)
    alpha_px = np.minimum(P["lens_k"] * (rs_px ** 2) / r_px, P["lens_max"] * rs_px)

    # 引力波：只在波前附近的一圈起作用，向外衰减
    rw = wave_radius(t)
    if rw > 0:
        d = r - rw
        w = P["gw_width"] * (1.0 + 0.55 * r)        # 波包随半径变宽
        # 双包络：窄的"波前" + 宽的"尾迹"，避免出现一个清晰球壳
        narrow = np.exp(-(d ** 2) / (2 * w ** 2))
        wake = np.exp(-(d ** 2) / (2 * (w * 3.4) ** 2))
        lead_fade = np.clip((d + 1.4 * w) / (1.6 * w), 0, 1)   # 前缘渐入
        env = (0.26 * narrow * lead_fade + 0.74 * wake)
        decay = 1.0 / (1.0 + (r) / (2.2 * rs)) ** P["gw_decay"]
        th = np.arctan2(y, x)
        # 角向扰动，避免出现完美同心圆
        jitter = 0.9 * np.sin(3 * th + 1.6) + 0.6 * np.sin(5 * th - 0.7)
        phase = P["gw_k"] * (r - rw) + jitter
        phase2 = 2.1 * P["gw_k"] * (r - rw) + 1.7 * jitter
        wave = env * decay * P["gw_amp"] * (0.72 * np.sin(phase) + 0.28 * np.sin(phase2))
        quad = np.cos(2 * th)
        dr = wave * quad
        dth = 1.15 * wave * np.sin(2 * th)
        dxw = dr * ux - dth * (-uy)
        dyw = dr * uy - dth * (ux)
    else:
        dxw = np.zeros_like(r)
        dyw = np.zeros_like(r)

    dx = alpha_px * ux + dxw * scale
    dy = alpha_px * uy + dyw * scale
    return dx, dy, r


def warp(bg, dx, dy):
    H, W = bg.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    sx = xx + dx; sy = yy + dy
    out = np.empty_like(bg)
    for c in range(3):
        out[..., c] = map_coordinates(bg[..., c], [sy, sx], order=1, mode="reflect")
    return out


# ----------------------------------------------------------------- 黑洞几何

def shadow_radius(theta, t):
    """可变形的阴影边界半径（相对 rs）"""
    rs = 1.0
    tt = t - P["t_deform"]
    if tt < 0:
        return rs
    amp = P["deform_amp"] * np.exp(-tt / P["deform_tau"])
    if amp < 1e-3:
        return rs
    # 阻尼振动 × 四极形变 + 月牙偏移
    osc = np.cos(P["deform_w"] * tt)
    a = amp * osc
    r = rs * (1 + a * np.cos(2 * theta) * 0.9 + a * 0.35)
    # 单侧压弯（月牙）
    r = r * (1 - 0.55 * amp * np.clip(np.cos(theta - 1.1), 0, 1))
    return r


def draw_shadow_and_ring(img, W, H, t):
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (xx / W - P["bx"]) * aspect
    y = (yy / H - P["by"])
    r = np.sqrt(x * x + y * y) + 1e-9
    th = np.arctan2(y, x)
    rs = P["rs"]
    rr = shadow_radius(th, t) * rs

    inside = r < rr
    # 阴影：压到近黑，但保留极弱的暖边（贴合 PIA20697 的小阴影）
    img[inside] *= 0.02
    # 光子环：贴边界
    ring_w = rs * 0.045
    ring = np.exp(-((r - rr) ** 2) / (2 * ring_w ** 2))
    warm = np.array([1.00, 0.66, 0.36], np.float32)
    img += ring[..., None] * warm * (P["ring_gain"] * (0.38 + 0.10 * np.sin(2.0 * t)))
    # 环内缘的白热
    ring_in = np.exp(-((r - rr * 0.985) ** 2) / (2 * (ring_w * 0.45) ** 2))
    img += ring_in[..., None] * np.array([0.95, 0.88, 0.75], np.float32) * 0.35
    return img


# ----------------------------------------------------------------- 吸积盘

def draw_disk(img, W, H, t):
    """薄盘：内缘暖白 → 外侧金色指数衰减；连续环（不是两团亮斑）；留暗间隙"""
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (xx / W - P["bx"]) * aspect
    y = (yy / H - P["by"])
    rs = P["rs"]
    ey = y / P["disk_tilt"]
    r = np.sqrt(x * x + ey * ey) / rs

    r_in, r_out = P["disk_in"], P["disk_out"]

    # 引力波：只让外缘轻微弯折（不发光）
    rw = wave_radius(t)
    if rw > 0:
        bend = 0.05 * np.exp(-((r * rs - rw) ** 2) / (2 * (P["gw_width"] * 1.8) ** 2))
        th0 = np.arctan2(ey, x)
        r = r * (1 + bend * np.cos(2 * th0 + P["gw_k"] * (r * rs - rw)))

    inside = smoothstep(r_in - 0.10, r_in + 0.16, r)
    # 环状亮度：内缘一个窄峰 + 外侧逐渐衰减的裙
    ring = np.exp(-np.clip(r - r_in, 0, None) / 0.70) * 0.62
    skirt = np.exp(-np.clip(r - r_in, 0, None) / 3.2) * 0.38
    radial = (0.85 * ring + skirt) * inside
    radial *= (1 - smoothstep(r_out - 1.6, r_out + 0.6, r))

    dop = 0.55 + 0.45 * np.clip(0.5 - x / (r_out * rs) * 1.05, 0, 1)
    # 竖向厚度：半高宽约 0.28 rs，保证是一条连续细带而不是两点
    thin = np.exp(-((ey / rs) ** 2) / (2 * 0.30 ** 2))

    prof = radial * dop * (0.25 + 0.75 * thin)

    # 颜色：内缘暖白，外侧金橙
    heat = np.clip(1.0 - (r - r_in) / 3.4, 0, 1) ** 1.2
    color = (np.array([1.00, 0.42, 0.12], np.float32) * (1 - heat)[..., None]
             + np.array([1.00, 0.90, 0.74], np.float32) * heat[..., None])

    img += prof[..., None] * color * P["disk_gain"] * 1.65
    return img


# ----------------------------------------------------------------- 潮汐流 + 恒星

def star_state(t):
    """恒星在时刻 t 的 (半径, 角度)，半径以画面短边为单位"""
    tau = np.clip((t - 0.55) / (P["t_plunge"] - 0.55), 0, 1)
    e = ease_in_out(tau)
    r = 0.40 * (1 - e) + 0.052 * e ** 2.2
    ang = -1.15 + tau * 3.9
    return r, ang, tau


def stream_points(t, span=1.15, n=90):
    """前导臂：恒星未来的落轨路径；尾臂：过去的轨迹"""
    r0, a0, tau0 = star_state(t)
    lead, trail = [], []
    for i in range(n):
        sf = i / (n - 1)
        tp = t + sf * span * (1.0 - 0.30 * tau0)
        r, ang, tau = star_state(tp)
        lead.append((r * np.cos(ang), r * np.sin(ang) * 0.72, sf))
        if r < 0.058:
            break
    for i in range(n):
        sf = i / (n - 1)
        tp = t - sf * span
        if tp < 0.55:
            break
        r, ang, tau = star_state(tp)
        trail.append((r * np.cos(ang), r * np.sin(ang) * 0.72, sf))
    return lead, trail


def draw_stream(img, W, H, t):
    """潮汐流：单条主带（平滑渐细）+ 宽度扰动 + 碎屑"""
    lead, trail = stream_points(t)
    if not lead and not trail:
        return draw_star_only(img, W, H, t)
    SS = 2
    aspect = W / H
    rng = np.random.default_rng(int(t * 89) + 11)

    layer = Image.new("RGBA", (W * SS, H * SS), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)

    def arm(pts, incoming):
        if len(pts) < 3:
            return
        src = np.array([[q[0], q[1], q[2]] for q in pts], dtype=np.float32)
        u = np.linspace(0, 1, len(src))
        nn = max(60, len(src) * 3)
        uu = np.linspace(0, 1, nn)
        xs = np.interp(uu, u, src[:, 0]); ys = np.interp(uu, u, src[:, 1])
        sp = np.interp(uu, u, src[:, 2])
        X = (xs / aspect + P["bx"]) * W * SS
        Y = (ys + P["by"]) * H * SS
        for i in range(nn):
            a_ = sp[i]
            # 宽度沿路径做低频扰动（让边缘不规整）
            wob = 1.0 + 0.18 * np.sin(a_ * 19 + t * 3.1 + (1.9 if incoming else 0.0))
            base = (1 - a_) ** 0.62 * 8.8 + 0.55
            if incoming:
                rad = base * wob * 0.92
                mixc = min(1.0, a_ * 1.55)
                alpha = int(150 * a_ ** 0.85 + 10)
            else:
                rad = base * wob
                mixc = min(0.5, a_ * 0.8)
                alpha = int(120 * (1 - a_) ** 1.05 + 8)
            col = (int(206 * (1 - mixc) + 255 * mixc),
                   int(224 * (1 - mixc) + 110 * mixc),
                   int(255 * (1 - mixc) + 38 * mixc))
            rr = rad * SS
            d.ellipse([X[i] - rr, Y[i] - rr, X[i] + rr, Y[i] + rr], fill=col + (alpha,))
        # 碎屑
        for _ in range(int(26 if incoming else 14)):
            k = int(rng.integers(0, nn))
            a_ = sp[k]
            if a_ < 0.10:
                continue
            jx = rng.normal(0, 7.5 * (1 - a_) + 1.5)
            jy = rng.normal(0, 7.5 * (1 - a_) + 1.5)
            Xd = X[k] + jx * SS
            Yd = Y[k] + jy * SS
            rr = (rng.random() * 1.5 + 0.4) * SS
            am = int((110 if incoming else 70) * rng.random() + 18)
            col = (240, int(196 + 40 * rng.random()), int(150 + 70 * rng.random()))
            d.ellipse([Xd - rr, Yd - rr, Xd + rr, Yd + rr], fill=col + (am,))

    arm(lead, True)
    arm(trail, False)

    small = layer.resize((W, H), Image.LANCZOS)
    arr = np.asarray(small, dtype=np.float32) / 255.0
    al = arr[..., 3:4] * 0.92
    img = img * (1 - al) + arr[..., :3] * al * 1.50
    return draw_star_only(img, W, H, t)


def draw_star_only(img, W, H, t):
    """恒星本体 + 光晕"""
    r, ang, tau = star_state(t)
    if tau >= 0.995:
        return img
    aspect = W / H
    XS = (r * np.cos(ang) / aspect + P["bx"]) * W
    YS = (r * np.sin(ang) * 0.72 + P["by"]) * H
    rad = max(1.8, 5.2 * (1 - tau * 0.55))
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    rr2 = (xx - XS) ** 2 + (yy - YS) ** 2
    core = np.exp(-rr2 / (2 * (rad * 0.85) ** 2))
    glow = np.exp(-rr2 / (2 * (rad * 2.6) ** 2)) * 0.55
    halo = np.exp(-rr2 / (2 * (rad * 8.0) ** 2)) * 0.16
    star = core * 2.6 + glow + halo
    return img + star[..., None] * np.array([0.88, 0.94, 1.0], np.float32)


def draw_flash(img, W, H, t):
    dt = t - P["t_flash"]
    if dt < 0 or dt > P["flash_dur"] * 1.6:
        return img
    # 平滑包络（0.6–0.8s）
    env = np.sin(np.pi * np.clip(dt / P["flash_dur"], 0, 1)) ** 1.6
    if dt > P["flash_dur"]:
        env *= max(0.0, 1 - (dt - P["flash_dur"]) / (P["flash_dur"] * 0.6))
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (xx / W - P["bx"]) * aspect
    y = (yy / H - P["by"])
    r = np.sqrt(x * x + y * y) + 1e-6
    rs = P["rs"]
    # 局部橙色耀斑，从落点扩散并与内侧盘混合
    ang = np.arctan2(y, x)
    fall = np.exp(-((r - rs * 1.35) ** 2) / (2 * (rs * 0.95) ** 2))
    lobe = 0.55 + 0.45 * np.cos(ang - 0.9)
    flare = fall * lobe * env
    img += flare[..., None] * np.array([1.0, 0.46, 0.14], np.float32) * 1.05
    # 中心提亮
    core = np.exp(-(r / (rs * 1.15)) ** 2) * env
    img += core[..., None] * np.array([1.0, 0.80, 0.55], np.float32) * 0.75
    return img


def draw_wavefront_hint(img, W, H, t):
    """极细的中性蓝白波前线：alpha 很低，不是亮环"""
    rw = wave_radius(t)
    if rw <= 0:
        return img
    aspect = W / H
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    x = (xx / W - P["bx"]) * aspect
    y = (yy / H - P["by"])
    r = np.sqrt(x * x + y * y)
    r_px = r * min(W, H)
    rw_px = rw * min(W, H)
    line = np.exp(-((r_px - rw_px) ** 2) / (2 * 1.1 ** 2))
    fade = 1.0 / (1.0 + rw_px / 260.0)
    img += line[..., None] * np.array([0.55, 0.72, 1.0], np.float32) * (0.055 * fade)
    return img


def draw_star_streaks(img, W, H, t, stars):
    """波前附近的亮星被拉成短弧（透镜感的关键证据）"""
    rw = wave_radius(t)
    if rw <= 0 or not stars:
        return img
    aspect = W / H
    rw_px = rw * min(W, H)
    half = P["gw_width"] * min(W, H) * 2.2
    layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    for (sx, sy, amp) in stars:
        cx = (sx / W - P["bx"]) * aspect
        cy = (sy / H - P["by"])
        r_px = np.hypot(cx, cy) * min(W, H)
        dist = abs(r_px - rw_px)
        if dist > half:
            continue
        k = 1.0 - dist / half
        # 切向方向（弧沿径向被拉长 → 用径向作长轴）
        nx, ny = cx / (r_px / min(W, H) + 1e-9), cy / (r_px / min(W, H) + 1e-9)
        length = (6 + 26 * k) * (amp / 3.0)
        wid = 1.6 + 1.4 * k
        # 用短线模拟拉长
        d.line([(sx - nx * length, sy - ny * length),
                (sx + nx * length, sy + ny * length)],
               fill=(215, 232, 255, int(120 * k + 30)), width=int(max(1, wid)))
    arr = np.asarray(layer, dtype=np.float32) / 255.0
    al = arr[..., 3:4] * 0.75
    return img * (1 - al) + arr[..., :3] * al * 1.8


# ----------------------------------------------------------------- 后期

def post(img, t):
    if HAS_SCIPY:
        b1 = gaussian_filter(img, (3.2, 3.2, 0))
        b2 = gaussian_filter(img, (9.5, 9.5, 0))
        img = img + P["bloom"] * (0.55 * b1 + 0.45 * b2)
    img = img * P["exposure"]
    img = img / (1.0 + img)            # Reinhard
    img = np.clip(img, 0, 1) ** P["gamma"]
    # 冷暗部
    img[..., 2] = np.clip(img[..., 2] * 1.04, 0, 1)
    # 暗角
    H, W = img.shape[:2]
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    u = (xx / W - 0.5) * 2; v = (yy / H - 0.5) * 2
    vig = 1 - P["vignette"] * np.clip((u * u + v * v) * 0.5, 0, 1)
    img *= vig[..., None]
    # 颗粒
    rng = np.random.default_rng(999 + int(t * FPS))
    img = np.clip(img + rng.normal(0, P["grain"], (H, W, 1)).astype(np.float32), 0, 1)
    return img


# ----------------------------------------------------------------- 主渲染

def render_frame(t, cache):
    W, H = P["W"], P["H"]
    if "bg" not in cache:
        cache["bg"], cache["stars"] = build_background(W, H)
    dx, dy, r = displacement(W, H, t)
    img = warp(cache["bg"], dx, dy)
    img = draw_disk(img, W, H, t)
    img = draw_stream(img, W, H, t)
    img = draw_flash(img, W, H, t)
    img = draw_shadow_and_ring(img, W, H, t)
    img = post(img, t)
    return (img[..., ::-1] * 255).astype(np.uint8)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--w", type=int, default=960)
    ap.add_argument("--h", type=int, default=540)
    ap.add_argument("--still", type=float, default=None)
    ap.add_argument("--video", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    P["W"], P["H"] = a.w, a.h
    here = os.path.dirname(os.path.abspath(__file__))
    cache = {}

    if a.still is not None:
        t0 = time.time()
        frame = render_frame(a.still, cache)
        out = a.out or os.path.join(here, f"still_{a.still:04.1f}.png")
        ok, buf = cv2.imencode(".png", frame)
        buf.tofile(out)          # OpenCV 写不了非 ASCII 路径
        print(f"t={a.still}s  {time.time()-t0:.2f}s → {out}")
        return

    if a.video:
        out = a.out or os.path.join(here, "blackhole_gw.mp4")
        n = int(DUR * FPS)
        import tempfile, shutil
        # 先写 ASCII 临时路径，最后再搬（OpenCV 不支持非 ASCII 路径）
        tmp_mp4 = os.path.join(tempfile.gettempdir(), "bh_gw_%d.mp4" % os.getpid())
        vw = cv2.VideoWriter(tmp_mp4, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (P["W"], P["H"]))
        t0 = time.time()
        for i in range(n):
            vw.write(render_frame(i / FPS, cache))
            if i % 24 == 0:
                print(f"  {i}/{n}  {(time.time()-t0)/(i+1)*1000:.0f} ms/帧", flush=True)
        vw.release()
        shutil.move(tmp_mp4, out)
        print(f"完成 {n} 帧 / {DUR}s → {out}")


if __name__ == "__main__":
    main()
