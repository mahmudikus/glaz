"""
danganronpa_face.py — ОДИН файл со всеми комплектующими внутри.
Лицо в стилистике Danganronpa: глаза (следят за курсором), брови, нос, рот,
волосы, тени, глитч, моргание. Внешних ассетов нет — всё процедурно.
Запуск: python danganronpa_face.py (зависимости доустановятся сами)
"""
try:
    import numpy as np
    import pygame
except ImportError: # авто-доустановка для «одного файла»
    import subprocess
    import sys
    subprocess.check_call([sys.executable, "-m", "pip", "install", "pygame", "numpy"])
    import numpy as np
    import pygame

import math
import random
import sys

# ─── Конфиг ─────────────────────────────────────────────────────
COLS, ROWS = 200, 112 # если тормозит — уменьши
FPS = 60
FONT_SIZE = 9
SCHEME = "crimson" # crimson | blue | green | purple
FULLSCREEN = True
RAMP = " .`'^\",:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhao*#MW&8%B@$"
SCHEMES = {
    "crimson": (180, 20, 20),
    "blue": (20, 80, 180),
    "green": (20, 120, 40),
    "purple": (120, 20, 160),
}


def smoothstep(a, b, x):
    t = max(0.0, min(1.0, (x - a) / (b - a)))
    return t * t * (3 - 2 * t)


# ─── Компонент: текстура радужки (генерируется, не грузится) ────
def generate_iris_texture(size=512, scheme=SCHEME):
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    dx = (xx - size / 2) / (size / 2)
    dy = (yy - size / 2) / (size / 2)
    dist = np.sqrt(dx * dx + dy * dy)
    ang = np.arctan2(dy, dx)
    base = np.array(SCHEMES.get(scheme, SCHEMES["crimson"]), dtype=np.float32)

    r = base[0] + 40 * np.sin(ang * 7 + dist * 15)
    g = base[1] + 20 * np.sin(ang * 11 + dist * 8)
    b = base[2] + 20 * np.cos(ang * 5 + dist * 12)
    ray = 0.6 + 0.4 * np.sin(ang * 40 + dist * 30)
    ring = 0.85 + 0.15 * np.sin(dist * 60)
    factor = np.clip(1.0 - dist ** 1.5, 0, 1)
    mask = (dist <= 1.0)[..., None]

    tex = np.stack([r * ray * ring * factor,
                    g * ray * ring * factor,
                    b * ray * ring * factor], axis=-1) * mask
    tex += np.random.RandomState(42).randn(size, size, 3) * 8
    return np.clip(tex, 0, 255)


# ─── Компонент: кэш глифов (скорость) ───────────────────────────
class GlyphCache:
    def __init__(self, font):
        self.font = font
        self.cache = {}

    def get(self, ch, color):
        q = (color[0] // 16 * 16, color[1] // 16 * 16, color[2] // 16 * 16)
        key = (ch, q)
        s = self.cache.get(key)
        if s is None:
            s = self.font.render(ch, True, q)
            self.cache[key] = s
        return s


# ─── Компонент: ГЛАЗ (внутри файла, не отдельная программа) ─────
class Eye:
    def __init__(self, x, y, size):
        self.x, self.y, self.size = x, y, size
        self.iris = generate_iris_texture()
        self.yaw = self.pitch = 0.0
        self.pupil_scale = 1.0
        self.lid_open = 0.8
        self.blink = 0.0
        self.blinking = False
        self.timer = random.uniform(0, 2)
        self.next_blink = random.uniform(2.5, 5.0)
        self.expression = 0.0

    def update(self, dt, mx, my, w, h):
        dx = (mx - w / 2) / (w / 2)
        dy = (my - h / 2) / (h / 2)
        self.yaw += (np.clip(dx * 0.4, -0.4, 0.4) - self.yaw) * 4 * dt
        self.pitch += (np.clip(dy * 0.3, -0.3, 0.3) - self.pitch) * 4 * dt
        speed = math.hypot(dx, dy)
        self.pupil_scale = float(np.clip(1 + speed * 0.2 + self.expression * 0.3, 0.5, 2.0))

        self.timer += dt
        if not self.blinking and self.timer > self.next_blink:
            self.blinking = True
            self.timer = 0.0
            self.next_blink = random.uniform(2.5, 5.0)
        if self.blinking:
            self.blink = min(self.blink + dt * 10, 1.0)
            if self.blink >= 1.0:
                self.blinking = False
        else:
            self.blink = max(self.blink - dt * 8, 0.0)
        self.lid_open = 0.8 * (1.0 - self.blink * 0.9)

    def render(self, cg, kg, cols, rows):
        ecx = (self.x + 1) / 2 * cols
        ecy = (self.y + 1) / 2 * rows
        er = self.size * min(cols, rows) / 2
        r0, r1 = max(0, int(ecy - er)), min(rows, int(ecy + er) + 1)
        c0, c1 = max(0, int(ecx - er)), min(cols, int(ecx + er) + 1)
        th, tw = self.iris.shape[:2]

        for row in range(r0, r1):
            for col in range(c0, c1):
                nx = (col - ecx) / er
                ny = (row - ecy) / er
                dist = math.hypot(nx, ny)
                if dist > 1.0:
                    continue

                lid_top = -0.3 + (1.0 - self.lid_open) * 0.4
                lid_bot = 0.3 - (1.0 - self.lid_open) * 0.4
                if ny < lid_top or ny > lid_bot:
                    continue

                nx2 = nx - self.yaw * 0.25
                ny2 = ny - self.pitch * 0.2
                d2 = math.hypot(nx2, ny2)
                a2 = math.atan2(ny2, nx2)

                if d2 < 0.2 / self.pupil_scale: # зрачок
                    cg[row][col] = '█'
                    kg[row][col] = (0, 0, 0)
                    continue

                if d2 < 0.5: # радужка
                    u = min(0.999, max(0.0, 0.5 + math.cos(a2) * d2))
                    v = min(0.999, max(0.0, 0.5 + math.sin(a2) * d2))
                    rgb = self.iris[int(v * (th - 1)), int(u * (tw - 1))]
                    lum = 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2]
                    idx = max(0, min(len(RAMP) - 1, int(lum / 255 * (len(RAMP) - 1))))
                    cg[row][col] = RAMP[idx]
                    kg[row][col] = (int(rgb[0]), int(rgb[1]), int(rgb[2]))
                else: # склера + вены
                    base = int(200 - dist * 50)
                    vein = 0
                    for va in (0.3, 1.1, 2.2, 3.5, 4.8, 5.7):
                        vd = abs(a2 - va)
                        vd = min(vd, 2 * math.pi - vd)
                        if vd < 0.1:
                            vein = max(vein, int((1 - vd / 0.1) * 150))
                    r = min(255, base + vein)
                    g = max(0, base - 80 - vein)
                    b = max(0, base - 80 - vein)
                    idx = max(1, int((r + g + b) / 3 / 255 * (len(RAMP) - 1)))
                    cg[row][col] = RAMP[idx]
                    kg[row][col] = (r, g, b)


# ─── Компонент: ЛИЦО (сборка всех частей) ───────────────────────
class DanganronpaFace:
    def __init__(self):
        self.left_eye = Eye(-0.35, -0.15, 0.25)
        self.right_eye = Eye(0.35, -0.15, 0.25)
        self.brow = 0.0
        self.mouth_open = 0.0
        self.expression = 0.0
        self.glitch = 0.0

    def update(self, dt, mx, my, w, h):
        self.left_eye.expression = self.right_eye.expression = self.expression
        self.left_eye.update(dt, mx, my, w, h)
        self.right_eye.update(dt, mx, my, w, h)
        self.brow += (self.expression * 0.3 - self.brow) * 2 * dt
        self.mouth_open += (self.expression * 0.6 - self.mouth_open) * 3 * dt
        if random.random() < 0.01:
            self.glitch = random.uniform(0.3, 0.8)
        self.glitch = max(0, self.glitch - dt * 1.5)

    def render(self, cg, kg, cols, rows):
        cx, cy = cols / 2, rows / 2
        self.left_eye.render(cg, kg, cols, rows)
        self.right_eye.render(cg, kg, cols, rows)
        self._brows(cg, kg, cols, rows)
        self._nose(cg, kg, cols, rows)
        self._mouth(cg, kg, cols, rows)
        self._hair(cg, kg, cols, rows, cx, cy)
        self._shadows(cg, kg, cols, rows, cx, cy)

    def _brows(self, cg, kg, cols, rows):
        for bx_n in (-0.35, 0.35):
            bx = int((bx_n + 1) / 2 * cols)
            by = int((-0.35 - self.brow + 1) / 2 * rows)
            bw, bh = int(0.3 * cols / 2), max(1, int(0.05 * rows / 2))
            for row in range(by - bh, by + bh):
                for col in range(bx - bw, bx + bw):
                    if 0 <= row < rows and 0 <= col < cols:
                        if math.hypot((col - bx) / bw, (row - by) / bh) < 1.0:
                            cg[row][col] = random.choice('█▓▒░')
                            kg[row][col] = (45, 35, 35)

    def _nose(self, cg, kg, cols, rows):
        nx, ny = cols // 2, int(0.6 * rows)
        ns = max(2, int(0.08 * min(cols, rows) / 2))
        for row in range(ny - ns, ny + ns):
            for col in range(nx - ns // 2, nx + ns // 2):
                if 0 <= row < rows and 0 <= col < cols and abs((row - ny) / ns) < 0.8:
                    cg[row][col] = random.choice(':;Il!')
                    kg[row][col] = (120, 100, 100)

    def _mouth(self, cg, kg, cols, rows):
        mx, my = cols // 2, int(0.675 * rows)
        mw = int(0.25 * cols / 2)
        mh = max(1, int((0.08 + self.mouth_open * 0.1) * rows / 2))
        for row in range(my - mh, my + mh):
            for col in range(mx - mw, mx + mw):
                if 0 <= row < rows and 0 <= col < cols:
                    d = math.hypot((col - mx) / mw, (row - my) / mh)
                    if d < 1.0:
                        if self.mouth_open > 0.3 and d < 0.7:
                            cg[row][col] = '█'
                            kg[row][col] = (40, 0, 0)
                        else:
                            cg[row][col] = random.choice('Il!i><~+')
                            kg[row][col] = (180, 80, 80)

    def _hair(self, cg, kg, cols, rows, cx, cy):
        for row in range(0, int(rows * 0.25)):
            for col in range(cols):
                nx = (col - cx) / cx
                ny = (row - cy) / cy
                if math.hypot(nx, ny + 0.5) < 0.8 + 0.2 * math.sin(nx * 10):
                    if random.random() < 0.7:
                        cg[row][col] = random.choice(RAMP[-15:])
                        kg[row][col] = (35, 25, 25)
        for side in (-1, 1):
            for row in range(int(rows * 0.15), int(rows * 0.6)):
                for col in range(int(cols * (0.5 + side * 0.35)),
                                 int(cols * (0.5 + side * 0.45))):
                    if 0 <= row < rows and 0 <= col < cols and random.random() < 0.6:
                        cg[row][col] = random.choice(RAMP[-10:])
                        kg[row][col] = (30, 20, 20)

    def _shadows(self, cg, kg, cols, rows, cx, cy):
        for row in range(int(rows * 0.2), int(rows * 0.7)):
            for col in range(int(cols * 0.2), int(cols * 0.8)):
                if cg[row][col] != ' ':
                    continue
                nx = (col - cx) / cx
                ny = (row - cy) / cy
                for ex in (-0.35, 0.35):
                    d = math.hypot(nx - ex, ny + 0.15)
                    if 0.25 < d < 0.4:
                        s = smoothstep(0.25, 0.4, d)
                        cg[row][col] = random.choice(' .`^,:;')
                        kg[row][col] = (int(40 * s), int(20 * s), int(20 * s))


# ─── Запуск ─────────────────────────────────────────────────────
def main():
    pygame.init()
    flags = pygame.FULLSCREEN if FULLSCREEN else 0
    screen = pygame.display.set_mode((0, 0) if FULLSCREEN else (1280, 720), flags)
    pygame.display.set_caption("Danganronpa ASCII Face")
    clock = pygame.time.Clock()
    W, H = screen.get_size()

    path = (pygame.font.match_font("consolas")
            or pygame.font.match_font("dejavusansmono")
            or pygame.font.match_font("monospace"))
    font = pygame.font.Font(path, FONT_SIZE) if path else pygame.font.SysFont(None, FONT_SIZE)
    info_font = pygame.font.Font(path, 12) if path else pygame.font.SysFont(None, 12)
    cache = GlyphCache(font)
    cell_w, cell_h = W / COLS, H / ROWS

    face = DanganronpaFace()
    running = True
    while running:
        dt = min(clock.tick(FPS) / 1000.0, 0.05)
        mx, my = pygame.mouse.get_pos()

        for e in pygame.event.get():
            if e.type == pygame.QUIT:
                running = False
            elif e.type == pygame.KEYDOWN:
                if e.key == pygame.K_ESCAPE:
                    running = False
                elif e.key == pygame.K_SPACE:
                    face.expression = 1.0 - face.expression
                elif e.key == pygame.K_g:
                    face.glitch = 1.0
                elif e.key == pygame.K_f:
                    pygame.display.toggle_fullscreen()
                    W, H = screen.get_size()
                    cell_w, cell_h = W / COLS, H / ROWS

        face.update(dt, mx, my, W, H)
        cg = [[' '] * COLS for _ in range(ROWS)]
        kg = [[(0, 0, 0)] * COLS for _ in range(ROWS)]
        face.render(cg, kg, COLS, ROWS)

        screen.fill((0, 0, 0))
        for row in range(ROWS):
            for col in range(COLS):
                ch = cg[row][col]
                if ch == ' ':
                    continue
                color = kg[row][col]
                if face.glitch > 0.3 and random.random() < face.glitch * 0.2:
                    color = tuple(max(0, min(255, c + random.randint(-80, 80))) for c in color)
                    ch = random.choice(RAMP)
                screen.blit(cache.get(ch, color), (col * cell_w, row * cell_h))

        label = 'SHOCKED' if face.expression > 0.5 else 'NEUTRAL'
        info = (f"[DANGANRONPA ASCII] {label} | glitch={face.glitch:.2f} | {COLS}x{ROWS} | "
                f"mouse=({mx},{my}) | SPACE=emotion G=glitch F=fullscreen ESC=exit")
        screen.blit(info_font.render(info, True, (255, 50, 50)), (5, H - 18))
        pygame.display.flip()

    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()
