"""
Real-Time Interactive Thermal Conduction with Hand Tracking & Virtual Thermometer
==================================================================================
GPU-accelerated 2D heat diffusion (Heat Equation PDE) over a live webcam feed.
Features:
- MiDaS Monocular Depth Estimation for dynamic thermal insulation barriers.
- MediaPipe Hand Tracking (Tasks API) -- fingertips and palms act as heat sources.
- Thermal Buoyancy & Convection (hot air rises naturally upwards).
- Virtual Digital Thermometer with real-time temperature probes, hotspot tracker,
  and thermal color scale HUD.
- Mouse interaction fallback.

Requirements:
    pip install torch torchvision opencv-python numpy timm mediapipe

Controls:
    Move hands in front of camera to paint heat!
    q / ESC             - quit
    1-4                 - switch colourmap (Inferno / Turbo / Magma / Hot)
    r                   - reset temperature field
    d                   - toggle depth-map debug overlay
    b                   - toggle thermal buoyancy / rising convection
    t                   - toggle digital thermometer & HUD scale bar
    s                   - save snapshot image
    +/-                 - increase / decrease heat intensity
    Mouse click/move    - inject heat with mouse probe
"""

import os
import time
from datetime import datetime
import cv2
import numpy as np
import torch
import torch.nn.functional as F
import mediapipe as mp

# ────────────────────────────── configuration ──────────────────────────────
THERMAL_ALPHA       = 0.35       # diffusion coefficient
COOLING_RATE        = 0.015      # ambient cooling per step
T_AMBIENT           = 0.0        # ambient simulation temperature (normalized)
HEAT_INJECT         = 2.0        # temperature injected per source
FINGERTIP_RADIUS    = 22         # heat brush radius for fingertips (pixels)
PALM_RADIUS         = 35         # heat brush radius for palm centre
DEPTH_EDGE_SIGMA    = 0.06       # depth gradient threshold for insulation
DEPTH_EVERY_N       = 2          # run depth model every N frames
SIM_SUBSTEPS        = 3          # diffusion substeps per frame for stability
BUOYANCY_COEFF      = 0.22       # thermal buoyancy coefficient (rising heat)

# Realistic physical temperature mapping (°C)
CELSIUS_AMBIENT     = 24.0       # Base room temperature in °C
CELSIUS_PER_UNIT    = 28.0       # Scaler for simulated heat to real °C

# Laplacian convolution kernel (weighted, sums to 0)
LAPLACIAN_KERNEL = torch.tensor(
    [[0.25, 0.50, 0.25],
     [0.50, -3.0, 0.50],
     [0.25, 0.50, 0.25]], dtype=torch.float32
).unsqueeze(0).unsqueeze(0)

# Colourmap options
COLORMAP_NAMES = ["INFERNO", "TURBO", "MAGMA", "HOT"]
COLORMAPS = [
    cv2.COLORMAP_INFERNO,
    cv2.COLORMAP_TURBO,
    cv2.COLORMAP_MAGMA,
    cv2.COLORMAP_HOT,
]

# Hand landmark indices (MediaPipe standard)
FINGERTIP_IDS = [8, 12, 16, 20, 4]   # index, middle, ring, pinky, thumb tips
FINGER_NAMES  = ["Index", "Middle", "Ring", "Pinky", "Thumb"]
WRIST_ID      = 0
MID_MCP_ID    = 9                      # middle finger MCP (for palm centre)

# Fingertip colours (BGR) for visual feedback
FINGERTIP_COLORS = [
    (0, 255, 255),   # yellow
    (0, 200, 255),   # orange
    (0, 140, 255),   # red-orange
    (180, 100, 255), # pink
    (255, 200, 0),   # cyan
]

# Hand connection lines for drawing skeleton
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),       # thumb
    (0,5),(5,6),(6,7),(7,8),       # index
    (5,9),(9,10),(10,11),(11,12),  # middle
    (9,13),(13,14),(14,15),(15,16),# ring
    (13,17),(17,18),(18,19),(19,20),# pinky
    (0,17),                        # palm base
]

# ────────────────────────────── MiDaS helpers ─────────────────────────────

def load_midas(device: torch.device):
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    model.to(device).eval()
    transforms = torch.hub.load("intel-isl/MiDaS", "transforms", trust_repo=True)
    return model, transforms.small_transform


@torch.no_grad()
def estimate_depth(frame_bgr, model, transform, device, h, w):
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    inp = transform(rgb).to(device)
    pred = model(inp).squeeze()
    pred = F.interpolate(
        pred.unsqueeze(0).unsqueeze(0), size=(h, w),
        mode="bilinear", align_corners=False,
    ).squeeze()
    d_min, d_max = pred.min(), pred.max()
    return (pred - d_min) / (d_max - d_min + 1e-6)


@torch.no_grad()
def compute_conduction_mask(depth, sigma=DEPTH_EDGE_SIGMA):
    dx = torch.zeros_like(depth)
    dy = torch.zeros_like(depth)
    dx[:, 1:-1] = (depth[:, 2:] - depth[:, :-2]) / 2.0
    dy[1:-1, :] = (depth[2:, :] - depth[:-2, :]) / 2.0
    edge_mag = torch.sqrt(dx * dx + dy * dy)
    return torch.exp(-(edge_mag ** 2) / (2.0 * sigma ** 2))


# ────────────────────────────── hand tracker ───────────────────────────────

class HandTracker:
    """Wraps MediaPipe Hands (compatible with v1.0+ new Tasks API)."""

    def __init__(self):
        base_options = mp.tasks.BaseOptions(
            model_asset_path=self._get_model_path()
        )
        options = mp.tasks.vision.HandLandmarkerOptions(
            base_options=base_options,
            running_mode=mp.tasks.vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.4,
            min_tracking_confidence=0.4,
        )
        self.detector = mp.tasks.vision.HandLandmarker.create_from_options(options)

    def _get_model_path(self):
        """Download the hand landmarker model if not cached."""
        import urllib.request
        cache_dir = os.path.join(os.path.expanduser("~"), ".cache", "mediapipe")
        os.makedirs(cache_dir, exist_ok=True)
        model_path = os.path.join(cache_dir, "hand_landmarker.task")
        if not os.path.exists(model_path):
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            print(f"Downloading hand landmarker model ...")
            urllib.request.urlretrieve(url, model_path)
            print("Download complete.")
        return model_path

    def process(self, frame_rgb: np.ndarray, timestamp_ms: int):
        """
        Process an RGB frame. Returns a list of hands, each hand is a list
        of 21 (x_norm, y_norm) tuples in [0,1] range.
        """
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)
        result = self.detector.detect_for_video(mp_image, timestamp_ms)
        hands = []
        if result.hand_landmarks:
            for hand_lms in result.hand_landmarks:
                pts = [(lm.x, lm.y) for lm in hand_lms]
                hands.append(pts)
        return hands

    def close(self):
        self.detector.close()


def draw_hand_skeleton(display, hand_pts, W, H):
    """Draw hand skeleton lines and landmark dots."""
    pixel_pts = [(int(x * W), int(y * H)) for (x, y) in hand_pts]
    # Draw connections
    for (a, b) in HAND_CONNECTIONS:
        if a < len(pixel_pts) and b < len(pixel_pts):
            cv2.line(display, pixel_pts[a], pixel_pts[b],
                     (200, 200, 200), 1, cv2.LINE_AA)
    # Draw landmark dots
    for pt in pixel_pts:
        cv2.circle(display, pt, 2, (255, 255, 255), -1, cv2.LINE_AA)


# ────────────────────────────── mouse fallback ─────────────────────────────

class MouseState:
    def __init__(self):
        self.x, self.y = -1, -1
        self.active = False

    def callback(self, event, x, y, flags, param):
        self.x, self.y = x, y
        if event == cv2.EVENT_LBUTTONDOWN:
            self.active = True
        elif event == cv2.EVENT_LBUTTONUP:
            self.active = False
        elif event == cv2.EVENT_MOUSEMOVE:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self.active = True


# ────────────────────────────── thermal engine ─────────────────────────────

class ThermalSim:
    def __init__(self, h, w, device):
        self.device = device
        self.h, self.w = h, w
        self.T = torch.full((h, w), T_AMBIENT, dtype=torch.float32, device=device)
        self.kernel = LAPLACIAN_KERNEL.to(device)
        self.grid_y = torch.arange(h, device=device).float().unsqueeze(1)
        self.grid_x = torch.arange(w, device=device).float().unsqueeze(0)

    def reset(self):
        self.T.fill_(T_AMBIENT)

    @torch.no_grad()
    def inject_heat(self, cx, cy, radius, amount=HEAT_INJECT):
        if cx < 0 or cy < 0 or cx >= self.w or cy >= self.h:
            return
        dist_sq = (self.grid_x - cx) ** 2 + (self.grid_y - cy) ** 2
        r_sq = float(radius * radius)
        brush = torch.exp(-dist_sq / (2.0 * r_sq * 0.25))
        brush = brush * (dist_sq <= r_sq).float()
        self.T = self.T + brush * amount

    @torch.no_grad()
    def step(self, conduction_mask, substeps=SIM_SUBSTEPS, buoyancy=BUOYANCY_COEFF):
        dt = 1.0 / substeps
        for _ in range(substeps):
            T4d = self.T.unsqueeze(0).unsqueeze(0)
            lap = F.conv2d(T4d, self.kernel, padding=1).squeeze()

            # Upward thermal buoyancy convection (hot fluid rises against gravity)
            if buoyancy > 0.0:
                # Upward advection velocity proportional to excess temperature
                v_up = torch.clamp((self.T - T_AMBIENT) * buoyancy, 0.0, 0.70)
                T_below = torch.zeros_like(self.T)
                T_below[:-1, :] = self.T[1:, :]
                T_below[-1, :] = T_AMBIENT
                convection = v_up * (T_below - self.T) * conduction_mask
            else:
                convection = 0.0

            self.T = self.T + dt * (
                THERMAL_ALPHA * lap * conduction_mask
                + convection
                - COOLING_RATE * (self.T - T_AMBIENT)
            )
        self.T.clamp_(T_AMBIENT - 0.1, 5.0)

    def to_celsius(self, t_val: float) -> float:
        """Convert simulation normalized temperature to Celsius."""
        return CELSIUS_AMBIENT + max(0.0, float(t_val)) * CELSIUS_PER_UNIT

    def get_temp_at(self, px: int, py: int) -> float:
        """Read temperature in Celsius at specific pixel coordinate."""
        if 0 <= px < self.w and 0 <= py < self.h:
            return self.to_celsius(self.T[py, px].item())
        return CELSIUS_AMBIENT

    def get_max_hotspot(self):
        """Locate pixel coordinate with highest temperature."""
        val, idx = torch.max(self.T.view(-1), dim=0)
        idx_val = int(idx.item())
        py = idx_val // self.w
        px = idx_val % self.w
        return px, py, self.to_celsius(val.item())

    @torch.no_grad()
    def render_heatmap(self, colormap_id=cv2.COLORMAP_INFERNO):
        T_cpu = self.T.cpu().numpy()
        t_vis = np.clip(T_cpu / 2.5, 0.0, 1.0)
        t_u8 = (t_vis * 255).astype(np.uint8)
        heatmap = cv2.applyColorMap(t_u8, colormap_id)
        return heatmap, t_vis


# ────────────────────────────── HUD & UI helpers ───────────────────────────

def draw_temp_badge(display, px, py, temp_c, label=""):
    """Draws a sleek digital thermometer capsule badge at (px, py)."""
    h, w = display.shape[:2]
    # Keep badge inside window bounds
    bx = min(max(px - 38, 10), w - 90)
    by = min(max(py - 24, 25), h - 15)

    text = f"{temp_c:.1f}°C"
    if label:
        text = f"{label}: {temp_c:.1f}°C"

    # Color code according to heat level
    if temp_c >= 75.0:
        accent_color = (0, 0, 255)       # bright red
    elif temp_c >= 45.0:
        accent_color = (0, 140, 255)     # orange
    elif temp_c >= 30.0:
        accent_color = (0, 220, 255)     # yellow
    else:
        accent_color = (255, 200, 100)   # cyan / cool

    # Draw semi-transparent background pill
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
    x1, y1 = bx - 4, by - th - 4
    x2, y2 = bx + tw + 4, by + 4

    overlay = display.copy()
    cv2.rectangle(overlay, (x1, y1), (x2, y2), (20, 20, 20), -1)
    cv2.rectangle(overlay, (x1, y1), (x2, y2), accent_color, 1)
    cv2.addWeighted(overlay, 0.75, display, 0.25, 0, display)

    cv2.putText(display, text, (bx, by), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1, cv2.LINE_AA)


def draw_hotspot_target(display, px, py, max_c):
    """Draws a precision tracking reticle over the hottest point in the scene."""
    if max_c < (CELSIUS_AMBIENT + 5.0):
        return

    # Pulsing crosshair
    radius = 12
    cv2.circle(display, (px, py), radius, (0, 0, 255), 1, cv2.LINE_AA)
    cv2.circle(display, (px, py), 2, (0, 255, 255), -1, cv2.LINE_AA)
    cv2.line(display, (px - 18, py), (px - 6, py), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(display, (px + 6, py), (px + 18, py), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(display, (px, py - 18), (px, py - 6), (0, 0, 255), 1, cv2.LINE_AA)
    cv2.line(display, (px, py + 6), (px, py + 18), (0, 0, 255), 1, cv2.LINE_AA)

    tag = f"HOTSPOT {max_c:.1f}°C"
    cv2.putText(display, tag, (px + 16, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.putText(display, tag, (px + 16, py - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (0, 160, 255), 1, cv2.LINE_AA)


def draw_thermal_scale_bar(display, colormap_id, W, H, max_c):
    """Draws a professional vertical temperature scale bar on the right side."""
    bar_w = 14
    bar_h = 160
    bar_x = W - 32
    bar_y = (H - bar_h) // 2

    # Generate smooth gradient
    grad = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(-1, 1)
    grad_color = cv2.applyColorMap(np.repeat(grad, bar_w, axis=1), colormap_id)

    # Frame background
    bg_x1, bg_y1 = bar_x - 6, bar_y - 18
    bg_x2, bg_y2 = W - 4, bar_y + bar_h + 18
    overlay = display.copy()
    cv2.rectangle(overlay, (bg_x1, bg_y1), (bg_x2, bg_y2), (20, 20, 20), -1)
    cv2.addWeighted(overlay, 0.70, display, 0.30, 0, display)

    display[bar_y:bar_y + bar_h, bar_x:bar_x + bar_w] = grad_color
    cv2.rectangle(display, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (200, 200, 200), 1)

    # Scale values: Max simulated ~ 2.5 -> 24 + 2.5 * 28 = 94°C (or max up to 150°C)
    t_top = CELSIUS_AMBIENT + 2.5 * CELSIUS_PER_UNIT
    t_mid = CELSIUS_AMBIENT + 1.25 * CELSIUS_PER_UNIT
    t_bot = CELSIUS_AMBIENT

    # Ticks & labels
    cv2.putText(display, f"{t_top:.0f}°C", (bar_x - 48, bar_y + 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (255, 255, 255), 1, cv2.LINE_AA)
    cv2.putText(display, f"{t_mid:.0f}°C", (bar_x - 48, bar_y + bar_h // 2 + 4),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(display, f"{t_bot:.0f}°C", (bar_x - 48, bar_y + bar_h),
                cv2.FONT_HERSHEY_SIMPLEX, 0.34, (180, 180, 180), 1, cv2.LINE_AA)

    # Indicator for current maximum scene temperature
    if max_c > CELSIUS_AMBIENT:
        norm_pos = np.clip((max_c - CELSIUS_AMBIENT) / (t_top - CELSIUS_AMBIENT), 0.0, 1.0)
        marker_y = int(bar_y + bar_h * (1.0 - norm_pos))
        pts = np.array([[bar_x - 3, marker_y], [bar_x - 8, marker_y - 4], [bar_x - 8, marker_y + 4]], np.int32)
        cv2.fillPoly(display, [pts], (0, 255, 255))


# ────────────────────────────── main loop ──────────────────────────────────

def main():
    # ── device ──
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"Using GPU: {torch.cuda.get_device_name(0)}")
    else:
        device = torch.device("cpu")
        print("CUDA not available -- falling back to CPU.")

    # ── webcam (with retry) ──
    import time as _time
    cap = None
    test_frame = None
    for attempt in range(10):
        for backend in [cv2.CAP_DSHOW, cv2.CAP_ANY]:
            cap = cv2.VideoCapture(0, backend)
            if cap.isOpened():
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
                cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
                for _ in range(5):
                    ret, test_frame = cap.read()
                    if ret and test_frame is not None:
                        break
                    _time.sleep(0.2)
                if ret and test_frame is not None:
                    break
            cap.release()
            cap = None
        if cap is not None and test_frame is not None:
            break
        print(f"  Webcam not ready, retrying ({attempt + 1}/10)...")
        _time.sleep(1.0)

    if cap is None or test_frame is None:
        print("ERROR: Cannot open webcam after 10 attempts.")
        return
    H, W = test_frame.shape[:2]
    print(f"Camera resolution: {W}x{H}")

    # ── MiDaS ──
    print("Loading MiDaS_small depth model ...")
    midas, midas_transform = load_midas(device)
    print("Model loaded OK")

    warmup = cv2.flip(test_frame, 1)
    depth_map = estimate_depth(warmup, midas, midas_transform, device, H, W)
    cond_mask = compute_conduction_mask(depth_map)

    # ── Hand Tracker ──
    print("Initializing hand tracking ...")
    tracker = HandTracker()
    print("Hand tracking ready")

    # ── thermal simulation ──
    sim = ThermalSim(H, W, device)

    # ── mouse (backup) ──
    mouse = MouseState()
    win_name = "Thermal Conduction - Hand Tracking & Thermometer"
    cv2.namedWindow(win_name, cv2.WINDOW_AUTOSIZE)
    cv2.setMouseCallback(win_name, mouse.callback)

    # ── state ──
    cmap_idx = 0
    show_depth = False
    show_thermometer = True
    enable_buoyancy = True
    heat_mult = 1.0
    frame_count = 0
    fps = 0.0
    fps_accum = 0.0
    fps_frames = 0
    start_time = time.perf_counter()

    print("\n" + "=" * 60)
    print(" Move your hands in front of the camera to paint heat!")
    print(" Controls:")
    print("   1-4    : switch colormap (Inferno / Turbo / Magma / Hot)")
    print("   b      : toggle thermal buoyancy (rising convection currents)")
    print("   t      : toggle virtual digital thermometer & scale HUD")
    print("   d      : toggle depth-map debug view")
    print("   s      : save snapshot image")
    print("   r      : reset heat simulation")
    print("   +/-    : adjust heat injection intensity")
    print("   q/ESC  : quit")
    print("=" * 60 + "\n")

    while True:
        t0 = time.perf_counter()

        ret, raw = cap.read()
        if not ret:
            break
        frame = cv2.flip(raw, 1)

        # ── depth (every N frames) ──
        if frame_count % DEPTH_EVERY_N == 0:
            depth_map = estimate_depth(frame, midas, midas_transform, device, H, W)
            cond_mask = compute_conduction_mask(depth_map)

        # ── hand tracking ──
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        timestamp_ms = int((time.perf_counter() - start_time) * 1000)
        hands = tracker.process(rgb_frame, timestamp_ms)

        heat_points = []   # list of (px, py, radius, color_idx, label)

        for hand_pts in hands:
            # Fingertips
            for i, tip_id in enumerate(FINGERTIP_IDS):
                if tip_id < len(hand_pts):
                    nx, ny = hand_pts[tip_id]
                    px = int(nx * W)
                    py = int(ny * H)
                    heat_points.append((px, py, FINGERTIP_RADIUS, i, FINGER_NAMES[i]))

            # Palm centre (midpoint of wrist and middle finger MCP)
            if WRIST_ID < len(hand_pts) and MID_MCP_ID < len(hand_pts):
                wx, wy = hand_pts[WRIST_ID]
                mx, my = hand_pts[MID_MCP_ID]
                palm_cx = int((wx + mx) / 2.0 * W)
                palm_cy = int((wy + my) / 2.0 * H)
                heat_points.append((palm_cx, palm_cy, PALM_RADIUS, -1, "Palm"))

        # ── inject heat from hands ──
        inject_amount = HEAT_INJECT * 0.12 * heat_mult
        for (hx, hy, hr, _, _) in heat_points:
            sim.inject_heat(hx, hy, hr, inject_amount)

        # ── mouse fallback / probe ──
        if mouse.active and 0 <= mouse.x < W and 0 <= mouse.y < H:
            sim.inject_heat(mouse.x, mouse.y, 20, HEAT_INJECT * 0.15 * heat_mult)

        # ── thermal physics step (Diffusion + Upward Buoyancy Convection) ──
        current_buoyancy = BUOYANCY_COEFF if enable_buoyancy else 0.0
        sim.step(cond_mask, SIM_SUBSTEPS, buoyancy=current_buoyancy)

        # ── render heatmap ──
        heatmap, alpha = sim.render_heatmap(COLORMAPS[cmap_idx])

        # ── blend ──
        alpha3 = np.stack([alpha, alpha, alpha], axis=-1).astype(np.float32)
        blended = (
            frame.astype(np.float32) * (1.0 - alpha3 * 0.85)
            + heatmap.astype(np.float32) * alpha3
        )
        display = np.clip(blended, 0, 255).astype(np.uint8)

        # ── draw hand skeleton ──
        for hand_pts in hands:
            draw_hand_skeleton(display, hand_pts, W, H)

        # ── draw heat brushes & probe thermometers ──
        for (hx, hy, hr, idx, lbl) in heat_points:
            if 0 <= hx < W and 0 <= hy < H:
                if idx >= 0:
                    color = FINGERTIP_COLORS[idx % len(FINGERTIP_COLORS)]
                else:
                    color = (0, 180, 255)   # palm = orange
                cv2.circle(display, (hx, hy), hr, color, 1, cv2.LINE_AA)
                cv2.circle(display, (hx, hy), 3, color, -1, cv2.LINE_AA)

                # Thermometer badge
                if show_thermometer:
                    temp_at_probe = sim.get_temp_at(hx, hy)
                    draw_temp_badge(display, hx, hy, temp_at_probe, label=lbl if idx < 0 else "")

        # ── mouse probe thermometer ──
        if show_thermometer and 0 <= mouse.x < W and 0 <= mouse.y < H:
            m_temp = sim.get_temp_at(mouse.x, mouse.y)
            cv2.drawMarker(display, (mouse.x, mouse.y), (0, 255, 200), cv2.MARKER_CROSS, 10, 1)
            draw_temp_badge(display, mouse.x, mouse.y, m_temp, label="Probe")

        # ── Hotspot tracker & Thermal Scale HUD ──
        hot_x, hot_y, max_temp = sim.get_max_hotspot()
        if show_thermometer:
            draw_hotspot_target(display, hot_x, hot_y, max_temp)
            draw_thermal_scale_bar(display, COLORMAPS[cmap_idx], W, H, max_temp)

        # ── depth overlay ──
        if show_depth:
            d_vis = (depth_map.cpu().numpy() * 255).astype(np.uint8)
            d_color = cv2.applyColorMap(d_vis, cv2.COLORMAP_MAGMA)
            d_small = cv2.resize(d_color, (W // 4, H // 4))
            display[8:8 + H // 4, 8:8 + W // 4] = d_small
            cv2.rectangle(display, (8, 8), (8 + W // 4, 8 + H // 4), (255, 255, 255), 1)

        # ── FPS & Status Header ──
        t1 = time.perf_counter()
        fps_accum += (t1 - t0)
        fps_frames += 1
        if fps_accum >= 0.5:
            fps = fps_frames / fps_accum
            fps_accum = 0.0
            fps_frames = 0

        n_hands = len(hands)
        buoy_str = "ON (Rising)" if enable_buoyancy else "OFF"
        info = f"FPS:{fps:.0f} | {COLORMAP_NAMES[cmap_idx]} | Hands:{n_hands} | Max:{max_temp:.1f}C | Buoyancy:{buoy_str}"
        cv2.putText(display, info, (12, 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(display, info, (10, 26),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 255, 220), 1, cv2.LINE_AA)

        cv2.imshow(win_name, display)

        # ── keyboard events ──
        key = cv2.waitKey(1) & 0xFF
        if key in (ord('q'), 27):
            break
        elif key == ord('1'):
            cmap_idx = 0
        elif key == ord('2'):
            cmap_idx = 1
        elif key == ord('3'):
            cmap_idx = 2
        elif key == ord('4'):
            cmap_idx = 3
        elif key == ord('r'):
            sim.reset()
        elif key == ord('d'):
            show_depth = not show_depth
        elif key == ord('t'):
            show_thermometer = not show_thermometer
        elif key == ord('b'):
            enable_buoyancy = not enable_buoyancy
            print(f"Thermal Buoyancy Convection: {'ENABLED' if enable_buoyancy else 'DISABLED'}")
        elif key == ord('s'):
            stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            fname = f"thermal_snapshot_{stamp}.png"
            cv2.imwrite(fname, display)
            print(f"Snapshot saved to {fname}")
        elif key in (ord('+'), ord('=')):
            heat_mult = min(heat_mult + 0.25, 5.0)
        elif key in (ord('-'), ord('_')):
            heat_mult = max(heat_mult - 0.25, 0.25)

        frame_count += 1

    tracker.close()
    cap.release()
    cv2.destroyAllWindows()
    print("Done.")


if __name__ == "__main__":
    main()
