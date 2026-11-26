"""2D pygame visualisation of the cancer care pathway.

Each column is a pathway stage; every dot is a patient (green = routine,
orange = urgent, red = critical; a black ring marks a patient whose condition
already worsened while waiting). The bottom panel shows resource occupancy.
"""
from __future__ import annotations

import numpy as np
import pygame

from environment import custom_env as ce

W, H = 1180, 640
BG, PANEL, TEXT, MUTED = (245, 247, 250), (255, 255, 255), (30, 41, 59), (100, 116, 139)
URGENCY_COLOR = {1: (34, 197, 94), 2: (245, 158, 11), 3: (220, 38, 38)}
STAGE_COLOR = [(226, 232, 240)] * 3 + [(219, 234, 254)] * 2 + [(254, 243, 199)] * 2 + [(237, 233, 254), (220, 252, 231)]
STAGE_COLOR = STAGE_COLOR[:9] + [(187, 247, 208)]


class PathwayRenderer:
    def __init__(self, mode: str, fps: int = 6):
        pygame.init()
        pygame.font.init()
        self.mode, self.fps = mode, fps
        if mode == "human":
            self.screen = pygame.display.set_mode((W, H))
            pygame.display.set_caption("Cancer Care Pathway Coordinator - RL environment")
            self.clock = pygame.time.Clock()
        else:
            self.screen = pygame.Surface((W, H))
        self.f_big = pygame.font.Font(None, 30)
        self.f_mid = pygame.font.Font(None, 22)
        self.f_small = pygame.font.Font(None, 18)

    def _text(self, s, font, pos, color=TEXT, center=False):
        img = font.render(s, True, color)
        rect = img.get_rect(center=pos) if center else img.get_rect(topleft=pos)
        self.screen.blit(img, rect)

    def draw(self, env):
        if self.mode == "human":
            for e in pygame.event.get():
                if e.type == pygame.QUIT:
                    self.close()
                    raise SystemExit
        s = self.screen
        s.fill(BG)
        self._text("Cancer Care Pathway Coordinator", self.f_big, (24, 14))
        self._text("Goal: start treatment as early as possible, urgent patients first", self.f_mid, (24, 44), MUTED)

        # ---- stage columns -------------------------------------------------------
        n_cols, margin, gap = 10, 24, 8
        col_w = (W - 2 * margin - gap * (n_cols - 1)) / n_cols
        top, col_h = 80, 400
        by_stage = {i: [] for i in range(n_cols)}
        for p in env.patients:
            by_stage[p["stage"]].append(p)
        for i in range(n_cols):
            x = margin + i * (col_w + gap)
            pygame.draw.rect(s, STAGE_COLOR[i], (x, top, col_w, col_h), border_radius=10)
            for k, line in enumerate(ce.STAGE_NAMES[i].split("\n")):
                self._text(line, self.f_mid, (x + col_w / 2, top + 16 + 16 * k), center=True)
            self._text(f"{len(by_stage[i])}", self.f_big, (x + col_w / 2, top + 70), center=True)
            plist = sorted(by_stage[i], key=lambda p: (-p["urgency"], -p["wait_time"]))
            for j, p in enumerate(plist):
                cx = x + 22 + (j % 3) * 30
                cy = top + 110 + (j // 3) * 34
                pygame.draw.circle(s, URGENCY_COLOR[p["urgency"]], (cx, cy), 12)
                if p["worsened"]:
                    pygame.draw.circle(s, (0, 0, 0), (cx, cy), 14, 2)
                self._text(str(p["wait_time"]), self.f_small, (cx, cy), (255, 255, 255), center=True)
            if i < n_cols - 1:
                self._text(">", self.f_mid, (x + col_w + gap / 2, top + col_h / 2), MUTED, center=True)

        # ---- resources panel ------------------------------------------------------
        py = top + col_h + 14
        pygame.draw.rect(s, PANEL, (margin, py, W - 2 * margin, 118), border_radius=10)
        res = [("Imaging slots", env._count(ce.IMAGING_PENDING), ce.IMAGING_CAP),
               ("CT slots", env._count(ce.CT_PENDING), ce.CT_CAP),
               ("Referral/treatment slots", env._count(ce.REFERRED), ce.TREAT_CAP)]
        for k, (name, used, cap) in enumerate(res):
            y = py + 14 + k * 30
            self._text(f"{name}: {used}/{cap}", self.f_mid, (margin + 14, y))
            for c in range(cap):
                col = (59, 130, 246) if c < used else (203, 213, 225)
                pygame.draw.rect(s, col, (margin + 230 + c * 34, y - 2, 28, 18), border_radius=4)

        n_done = sum(p["treated"] for p in env.patients)
        n_w = sum(p["worsened"] for p in env.patients)
        a = "-" if env.last_action is None else ce.ACTION_NAMES[env.last_action]
        valid_txt = "" if env.last_valid else "  (INVALID)"
        self._text(f"Step {env.step_count}/{env.max_steps}", self.f_mid, (560, py + 14))
        self._text(f"Return {env.ep_return:7.1f}", self.f_mid, (560, py + 44))
        self._text(f"Treated {n_done}/{len(env.patients)}", self.f_mid, (560, py + 74))
        self._text(f"Last action: {a}{valid_txt}", self.f_mid, (760, py + 14),
                   (220, 38, 38) if not env.last_valid else TEXT)
        self._text(f"Worsened while waiting: {n_w}", self.f_mid, (760, py + 44))
        for k, (u, lab) in enumerate([(1, "routine"), (2, "urgent"), (3, "critical")]):
            pygame.draw.circle(s, URGENCY_COLOR[u], (770 + k * 110, py + 90), 8)
            self._text(lab, self.f_small, (784 + k * 110, py + 84), MUTED)
        self._text("number in dot = steps waited", self.f_small, (24, H - 20), MUTED)

        if self.mode == "human":
            pygame.display.flip()
            self.clock.tick(self.fps)
            return None
        return np.transpose(np.array(pygame.surfarray.pixels3d(s)), (1, 0, 2)).copy()

    def close(self):
        pygame.display.quit()
        pygame.quit()