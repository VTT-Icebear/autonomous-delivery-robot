"""Pygame renderer — Split-Screen Robotics Studio Dashboard (Part 0, R1, R2, R3, R4).

Displays AT ONCE (meeting all Demo requirements):
- LEFT PANEL  : True World (ground-truth walls, hidden crates, true rays, both poses, planned path)
- RIGHT PANEL : Robot's Occupancy Map (unknown/free/occupied, projected rays, est_pose, A* path)
- BOTTOM DOCK : 4-card telemetry strip (Odometry, Kinematics/Noise, Map/Planner, Controls)

This is the ONLY module that converts physical metres to screen pixels.
"""

from __future__ import annotations

import math
from typing import Sequence

import pygame
import pygame.gfxdraw

import config
from kinematics import Pose, wrap_angle
from simulation import drift_label, goal_distances
from robot import RayMeasurement, Robot
from world import TrueWorld


def _draw_aa_circle(
    surface: pygame.Surface,
    x: int,
    y: int,
    radius: int,
    fill_color: tuple[int, int, int] | tuple[int, int, int, int] | None = None,
    border_color: tuple[int, int, int] | tuple[int, int, int, int] | None = None,
) -> None:
    """Draw a crisp anti-aliased circle using pygame.gfxdraw."""
    if radius <= 0:
        return
    if fill_color is not None:
        pygame.gfxdraw.filled_circle(surface, x, y, radius, fill_color)
        pygame.gfxdraw.aacircle(surface, x, y, radius, fill_color)
    if border_color is not None:
        pygame.gfxdraw.aacircle(surface, x, y, radius, border_color)


def _draw_dashed_line(
    surface: pygame.Surface,
    color: tuple[int, int, int] | tuple[int, int, int, int],
    start: tuple[int, int],
    end: tuple[int, int],
    width: int = 2,
    dash_len: float = 6.0,
    gap_len: float = 4.0,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
) -> None:
    """Draw a dashed line between two pixel points."""
    dx = end[0] - start[0]
    dy = end[1] - start[1]
    dist = math.hypot(dx, dy)
    if dist <= trim_start + trim_end + 1.0:
        return
    ux, uy = dx / dist, dy / dist
    cur = trim_start
    limit = dist - trim_end
    while cur < limit:
        seg_end = min(cur + dash_len, limit)
        p1 = (int(round(start[0] + ux * cur)), int(round(start[1] + uy * cur)))
        p2 = (int(round(start[0] + ux * seg_end)), int(round(start[1] + uy * seg_end)))
        pygame.draw.line(surface, color, p1, p2, width)
        cur += dash_len + gap_len


class Renderer:
    """Split-screen Robotics Dashboard showing True World, Robot Map, both poses & A* path."""

    def __init__(self) -> None:
        pygame.init()
        pygame.display.set_caption("Delivery Robot Studio — Autonomous Navigation (R1–R4)")
        self.screen = pygame.display.set_mode((config.WINDOW_W, config.WINDOW_H))
        self.peak_drift = 0.0

        # Typography: Segoe UI for labels, Consolas for tabular numeric telemetry
        self.font_title = pygame.font.SysFont("segoeui", 16, bold=True)
        self.font_subtitle = pygame.font.SysFont("segoeui", 11)
        self.font_panel = pygame.font.SysFont("segoeui", 12, bold=True)
        self.font_card_title = pygame.font.SysFont("segoeui", 11, bold=True)
        self.font_label = pygame.font.SysFont("segoeui", 11)
        self.font_label_bold = pygame.font.SysFont("segoeui", 11, bold=True)
        self.font_micro = pygame.font.SysFont("segoeui", 10, bold=True)
        self.font_mono_sm = pygame.font.SysFont("consolas", 12)
        self.font_mono_xs = pygame.font.SysFont("consolas", 11)
        self.font_badge = pygame.font.SysFont("consolas", 12, bold=True)
        self.font_cell = pygame.font.SysFont("segoeui", 13, bold=True)

        # Panel geometry (both panels share exact same metres-to-pixel scale!)
        self.cell_px = int(round(config.CELL_SIZE * config.SCALE))
        self.map_w_px = config.GRID_COLS * self.cell_px
        self.map_h_px = config.GRID_ROWS * self.cell_px

        self.map_y = config.HEADER_HEIGHT + config.PANEL_TITLE_H
        self.left_x = config.RULER_LEFT
        self.right_x = self.left_x + self.map_w_px + config.PANEL_GAP

        # Bottom telemetry dock geometry
        self.dock_y = self.map_y + self.map_h_px + config.RULER_BOTTOM + config.DOCK_GAP
        self.dock_x = 20
        self.dock_w = config.WINDOW_W - 40

        # Reusable alpha overlay surfaces (one per map panel for clean clipping)
        self.left_overlay = pygame.Surface((self.map_w_px, self.map_h_px), pygame.SRCALPHA)
        self.right_overlay = pygame.Surface((self.map_w_px, self.map_h_px), pygame.SRCALPHA)

        # Pre-rendered static True World map cache (rebuilt only on seed change)
        self._cached_seed: int | None = None
        self._static_true_map: pygame.Surface | None = None
        self._frame_count: int = 0

    # -----------------------------------------------------------------------
    # Coordinate transforms (metres <-> panel-local / screen pixels)
    # -----------------------------------------------------------------------
    def world_to_local(self, x_m: float, y_m: float) -> tuple[int, int]:
        """Convert metres to pixel coordinates relative to a map panel's top-left."""
        px = int(round(x_m * config.SCALE))
        py = int(round((config.WORLD_H - y_m) * config.SCALE))
        return px, py

    def world_to_screen(self, x_m: float, y_m: float, panel: str = "left") -> tuple[int, int]:
        """Convert physical world metres to screen pixels on 'left' or 'right' panel."""
        lx, ly = self.world_to_local(x_m, y_m)
        ox = self.left_x if panel == "left" else self.right_x
        return ox + lx, self.map_y + ly

    def screen_to_world(self, px: int, py: int) -> tuple[float, float] | None:
        """Convert a mouse click on EITHER the Left or Right map panel back to metres."""
        for ox in (self.left_x, self.right_x):
            if ox <= px <= ox + self.map_w_px and self.map_y <= py <= self.map_y + self.map_h_px:
                x_m = (px - ox) / config.SCALE
                y_m = config.WORLD_H - (py - self.map_y) / config.SCALE
                return x_m, y_m
        return None

    def _cell_rect_local(self, col: int, row: int) -> pygame.Rect:
        left = col * self.cell_px
        top = (config.GRID_ROWS - 1 - row) * self.cell_px
        return pygame.Rect(left, top, self.cell_px, self.cell_px)

    # -----------------------------------------------------------------------
    # Static True World map cache (Left Panel base)
    # -----------------------------------------------------------------------
    def _build_static_true_map(self, world: TrueWorld) -> pygame.Surface:
        surf = pygame.Surface((self.map_w_px, self.map_h_px), pygame.SRCALPHA)
        surf.fill(config.COLOR_FLOOR)

        for col in range(world.cols + 1):
            x_px = col * self.cell_px
            color = config.COLOR_GRID_MAJOR if (col % 2 == 0) else config.COLOR_GRID_MINOR
            pygame.draw.line(surf, color, (x_px, 0), (x_px, self.map_h_px), 1)
        for row in range(world.rows + 1):
            y_px = (world.rows - row) * self.cell_px
            color = config.COLOR_GRID_MAJOR if (row % 2 == 0) else config.COLOR_GRID_MINOR
            pygame.draw.line(surf, color, (0, y_px), (self.map_w_px, y_px), 1)

        self._draw_zone_pad(
            surf,
            self._cell_rect_local(*world.start_cell),
            config.COLOR_START_BG,
            config.COLOR_START_BORDER,
            config.COLOR_START_TEXT,
            "S",
        )
        self._draw_zone_pad(
            surf,
            self._cell_rect_local(*world.goal_cell),
            config.COLOR_GOAL_BG,
            config.COLOR_GOAL_BORDER,
            config.COLOR_GOAL_TEXT,
            "G",
        )

        # Drop shadows
        shadow_layer = pygame.Surface((self.map_w_px, self.map_h_px), pygame.SRCALPHA)
        for row in range(world.rows):
            for col in range(world.cols):
                if world.true_grid[row, col] == 1:
                    rect = self._cell_rect_local(col, row).move(3, 3)
                    if world.obstacle_grid[row, col] == 1:
                        pygame.draw.rect(shadow_layer, (15, 23, 42, 42), rect.inflate(-3, -3), border_radius=4)
                    else:
                        pygame.draw.rect(shadow_layer, (15, 23, 42, 34), rect)
        surf.blit(shadow_layer, (0, 0))

        self._draw_walls_on_surface(surf, world.wall_grid)

        # Hidden random delivery crates
        for row in range(world.rows):
            for col in range(world.cols):
                if world.obstacle_grid[row, col] == 1:
                    rect = self._cell_rect_local(col, row).inflate(-3, -3)
                    pygame.draw.rect(surf, config.COLOR_CRATE_BASE, rect, border_radius=4)
                    inner = rect.inflate(-5, -5)
                    pygame.draw.rect(surf, config.COLOR_CRATE_INNER, inner, border_radius=2)
                    pygame.draw.line(surf, config.COLOR_CRATE_TRIM, inner.topleft, inner.bottomright, 1)
                    pygame.draw.line(surf, config.COLOR_CRATE_TRIM, inner.topright, inner.bottomleft, 1)
                    pygame.draw.rect(surf, config.COLOR_CRATE_TRIM, rect, width=1, border_radius=4)

        return surf

    def _draw_walls_on_surface(self, surf: pygame.Surface, wall_grid) -> None:
        rows, cols = wall_grid.shape
        for row in range(rows):
            for col in range(cols):
                if wall_grid[row, col] == 1:
                    rect = self._cell_rect_local(col, row)
                    pygame.draw.rect(surf, config.COLOR_WALL_BASE, rect)
                    if row + 1 < rows and wall_grid[row + 1, col] == 0:
                        pygame.draw.line(surf, config.COLOR_WALL_TOP, rect.topleft, rect.topright, 2)
                    if col - 1 >= 0 and wall_grid[row, col - 1] == 0:
                        pygame.draw.line(surf, config.COLOR_WALL_TOP, rect.topleft, rect.bottomleft, 2)
                    if row - 1 >= 0 and wall_grid[row - 1, col] == 0:
                        pygame.draw.line(surf, config.COLOR_WALL_EDGE, rect.bottomleft, rect.bottomright, 2)
                    if col + 1 < cols and wall_grid[row, col + 1] == 0:
                        pygame.draw.line(surf, config.COLOR_WALL_EDGE, rect.topright, rect.bottomright, 2)

    def _draw_zone_pad(
        self,
        surf: pygame.Surface,
        rect: pygame.Rect,
        bg: tuple[int, int, int],
        border: tuple[int, int, int],
        text_color: tuple[int, int, int],
        letter: str,
    ) -> None:
        pad = rect.inflate(-3, -3)
        pygame.draw.rect(surf, bg, pad, border_radius=5)
        pygame.draw.rect(surf, border, pad, width=2, border_radius=5)
        label = self.font_cell.render(letter, True, text_color)
        surf.blit(label, label.get_rect(center=pad.center))

    # -----------------------------------------------------------------------
    # Dynamic Robot Occupancy Map rendering (Right Panel base)
    # -----------------------------------------------------------------------
    def _build_robot_map_surface(self, world: TrueWorld, robot: Robot) -> pygame.Surface:
        surf = pygame.Surface((self.map_w_px, self.map_h_px), pygame.SRCALPHA)
        surf.fill(config.COLOR_MAP_UNKNOWN)

        grid = robot.robot_map
        walls = robot.known_walls

        for row in range(robot.rows):
            for col in range(robot.cols):
                state = grid[row, col]
                rect = self._cell_rect_local(col, row)
                if state == config.CELL_UNKNOWN:
                    pygame.draw.rect(surf, config.COLOR_MAP_UNKNOWN_GRID, rect, width=1)
                elif state == config.CELL_FREE:
                    pygame.draw.rect(surf, config.COLOR_MAP_FREE, rect)
                    pygame.draw.rect(surf, config.COLOR_GRID_MINOR, rect, width=1)
                elif state == config.CELL_OCCUPIED and walls[row, col] == 0:
                    pygame.draw.rect(surf, config.COLOR_MAP_FREE, rect)
                    obs_rect = rect.inflate(-3, -3)
                    pygame.draw.rect(surf, config.COLOR_MAP_OBS_SEEN, obs_rect, border_radius=4)
                    pygame.draw.rect(surf, config.COLOR_MAP_OBS_BORDER, obs_rect, width=1, border_radius=4)

        self._draw_walls_on_surface(surf, walls)

        # Preserve the occupancy colour under S/G, including a blocked goal.
        for cell, letter, colour in ((world.start_cell, "S", config.COLOR_START_BORDER),
                                     (world.goal_cell, "G", config.COLOR_GOAL_BORDER)):
            rect = self._cell_rect_local(*cell).inflate(-3, -3)
            pygame.draw.rect(surf, colour, rect, width=2, border_radius=5)
            label = self.font_cell.render(letter, True, colour)
            surf.blit(label, label.get_rect(center=rect.center))

        return surf

    # -----------------------------------------------------------------------
    # Main draw entry point
    # -----------------------------------------------------------------------
    def draw(
        self,
        world: TrueWorld,
        robot: Robot,
        true_pose: Pose,
        rays: Sequence[RayMeasurement],
        v_l: float,
        v_r: float,
        noise_alpha: float,
        auto_mode: bool,
        show_rays: bool,
        collided: bool,
        paused: bool,
        target_xy: tuple[float, float] | None,
        true_trail: list[tuple[float, float]],
        est_trail: list[tuple[float, float]],
    ) -> None:
        """Render one complete frame of the split-screen dashboard."""
        self._frame_count += 1
        t_sec = self._frame_count * config.DT

        if self._cached_seed != world.seed or self._static_true_map is None:
            self._static_true_map = self._build_static_true_map(world)
            self._cached_seed = world.seed

        self.screen.fill(config.COLOR_BG)
        self.left_overlay.fill((0, 0, 0, 0))
        self.right_overlay.fill((0, 0, 0, 0))

        # 1. Header bar & Panel title strip
        self._draw_header(world.seed, robot.status, auto_mode, collided, paused)
        self._draw_panel_titles(robot)

        # 2. Panel borders
        for ox in (self.left_x, self.right_x):
            frame = pygame.Rect(ox - 2, self.map_y - 2, self.map_w_px + 4, self.map_h_px + 4)
            pygame.draw.rect(self.screen, config.COLOR_CARD_BORDER, frame, border_radius=4)

        # 3. Base maps
        self.screen.blit(self._static_true_map, (self.left_x, self.map_y))
        robot_map_surf = self._build_robot_map_surface(world, robot)
        self.screen.blit(robot_map_surf, (self.right_x, self.map_y))

        # 4. Metre rulers for BOTH panels
        self._draw_rulers(world, self.left_x)
        self._draw_rulers(world, self.right_x)

        # 5. Dynamic overlays on LEFT PANEL (True World)
        if show_rays and rays:
            self._draw_sensor_rays(self.left_overlay, true_pose, rays, config.COLOR_RAY_TRUE)
        self._draw_goal_pulse(self.left_overlay, world, t_sec)
        if auto_mode and robot.path_world:
            self._draw_planned_path(self.left_overlay, robot, alpha=185)
        self._draw_fading_trail(self.left_overlay, true_trail, rgb=(16, 185, 129), max_alpha=195, max_width=3)
        self._draw_fading_trail(self.left_overlay, est_trail, rgb=(56, 189, 248), max_alpha=150, max_width=2)
        if target_xy is not None:
            self._draw_target(self.left_overlay, robot.est_pose, target_xy, t_sec)
        self._draw_drift_connector(self.left_overlay, true_pose, robot.est_pose)
        self.screen.blit(self.left_overlay, (self.left_x, self.map_y))

        self._draw_true_robot(true_pose, v_l, v_r, collided, panel_x=self.left_x)
        self._draw_estimated_robot(robot.est_pose, panel_x=self.left_x)

        # 6. Dynamic overlays on RIGHT PANEL (Robot's Mind / Occupancy Grid + A* Path)
        if show_rays and rays:
            self._draw_sensor_rays(self.right_overlay, robot.est_pose, rays, config.COLOR_RAY_EST)
        self._draw_goal_pulse(self.right_overlay, world, t_sec)
        if auto_mode and robot.path_world:
            self._draw_planned_path(self.right_overlay, robot, alpha=245)
        self._draw_fading_trail(self.right_overlay, est_trail, rgb=(56, 189, 248), max_alpha=190, max_width=2)
        if target_xy is not None:
            self._draw_target(self.right_overlay, robot.est_pose, target_xy, t_sec)
        self.screen.blit(self.right_overlay, (self.right_x, self.map_y))

        self._draw_estimated_robot(robot.est_pose, panel_x=self.right_x, solid_style=True)

        # 7. Bottom 4-card Telemetry Dock
        self._draw_bottom_dock(robot, true_pose, v_l, v_r, noise_alpha, auto_mode, show_rays, collided)

        pygame.display.flip()

    # -----------------------------------------------------------------------
    # Header & Panel Title Strip
    # -----------------------------------------------------------------------
    def _draw_header(
        self,
        seed: int,
        robot_status: str,
        auto_mode: bool,
        collided: bool,
        paused: bool,
    ) -> None:
        header_rect = pygame.Rect(0, 0, config.WINDOW_W, config.HEADER_HEIGHT)
        pygame.draw.rect(self.screen, config.COLOR_HEADER_BG, header_rect)
        pygame.draw.line(
            self.screen,
            config.COLOR_CARD_BORDER,
            (0, config.HEADER_HEIGHT - 1),
            (config.WINDOW_W, config.HEADER_HEIGHT - 1),
            1,
        )

        _draw_aa_circle(self.screen, 24, config.HEADER_HEIGHT // 2, 6, config.COLOR_ROBOT_TRUE)
        title = self.font_title.render("DELIVERY ROBOT STUDIO", True, config.COLOR_TEXT)
        sub = self.font_subtitle.render(
            "R1 Kinematics  •  R2 Odometry  •  R3 Occupancy Grid  •  R4 A* Planner & Replanning",
            True,
            config.COLOR_TEXT_SUB,
        )
        self.screen.blit(title, (40, 6))
        self.screen.blit(sub, (40, 27))

        # Status badge logic
        if paused:
            status_text, dot_col, pill_bg, pill_border = "PAUSED", config.COLOR_ACCENT_AMBER, (58, 43, 18), (180, 122, 24)
        elif robot_status == "POSE_INVALID":
            status_text, dot_col, pill_bg, pill_border = "INVALID POSE", config.COLOR_WARN, (72, 20, 24), (220, 56, 56)
        elif not auto_mode:
            status_text, dot_col, pill_bg, pill_border = "MANUAL", config.COLOR_PATH, (46, 26, 68), (147, 74, 214)
        elif robot_status == "SCAN_STOP":
            status_text, dot_col, pill_bg, pill_border = "SCAN STOP", config.COLOR_ACCENT_AMBER, (58, 43, 18), (180, 122, 24)
        elif robot_status == "NO_PATH":
            status_text, dot_col, pill_bg, pill_border = "NO PATH!", config.COLOR_WARN, (72, 20, 24), (220, 56, 56)
        elif robot_status == "GOAL_REACHED":
            status_text, dot_col, pill_bg, pill_border = "ARRIVED (EST.)", config.COLOR_ACCENT_BLUE, (14, 52, 64), (36, 158, 198)
        elif collided:
            status_text, dot_col, pill_bg, pill_border = "COLLISION", config.COLOR_WARN, (64, 24, 28), (195, 58, 58)
        else:
            status_text, dot_col, pill_bg, pill_border = "NAVIGATING", config.COLOR_ROBOT_TRUE, (16, 48, 39), (26, 132, 95)

        right_cursor = config.WINDOW_W - config.RIGHT_PAD

        st_surf = self.font_badge.render(status_text, True, config.COLOR_TEXT)
        st_w = st_surf.get_width() + 32
        st_rect = pygame.Rect(right_cursor - st_w, 11, st_w, 28)
        pygame.draw.rect(self.screen, pill_bg, st_rect, border_radius=14)
        pygame.draw.rect(self.screen, pill_border, st_rect, width=1, border_radius=14)
        _draw_aa_circle(self.screen, st_rect.left + 13, st_rect.centery, 4, dot_col)
        self.screen.blit(st_surf, (st_rect.left + 23, st_rect.centery - st_surf.get_height() // 2))

        right_cursor = st_rect.left - 10

        seed_surf = self.font_badge.render(f"SEED #{seed}", True, config.COLOR_ACCENT_BLUE)
        seed_w = seed_surf.get_width() + 24
        seed_rect = pygame.Rect(right_cursor - seed_w, 11, seed_w, 28)
        pygame.draw.rect(self.screen, (18, 37, 56), seed_rect, border_radius=14)
        pygame.draw.rect(self.screen, (42, 118, 168), seed_rect, width=1, border_radius=14)
        self.screen.blit(seed_surf, seed_surf.get_rect(center=seed_rect.center))

    def _draw_panel_titles(self, robot: Robot) -> None:
        ty = config.HEADER_HEIGHT + 6
        _draw_aa_circle(self.screen, self.left_x + 6, ty + 8, 4, config.COLOR_ROBOT_TRUE)
        l_title = self.font_panel.render("TRUE WORLD  (Ground Truth — Physics & Raycast Only)", True, config.COLOR_TEXT)
        self.screen.blit(l_title, (self.left_x + 16, ty))

        stats = robot.get_map_stats()
        explored_pct = 0.0
        if stats["total"] > 0:
            explored_pct = 100.0 * (stats["free"] + stats["discovered_obs"]) / stats["total"]
        _draw_aa_circle(self.screen, self.right_x + 6, ty + 8, 4, config.COLOR_ROBOT_EST)
        r_title = self.font_panel.render(
            f"ROBOT'S MAP & A* PLAN  ({explored_pct:.0f}% Explored • Replans: {robot.replan_count})",
            True,
            config.COLOR_TEXT,
        )
        self.screen.blit(r_title, (self.right_x + 16, ty))

    # -----------------------------------------------------------------------
    # Architectural metre rulers
    # -----------------------------------------------------------------------
    def _draw_rulers(self, world: TrueWorld, panel_x: int) -> None:
        y_base = self.map_y + self.map_h_px + 2
        for xm in range(0, int(world.width) + 1, 2):
            lx, _ = self.world_to_local(float(xm), 0.0)
            px = panel_x + lx
            pygame.draw.line(self.screen, config.COLOR_TEXT_MUTED, (px, y_base), (px, y_base + 4), 1)
            lbl = self.font_mono_xs.render(f"{xm}m", True, config.COLOR_TEXT_SUB)
            self.screen.blit(lbl, (px - lbl.get_width() // 2, y_base + 6))

        x_base = panel_x - 2
        for ym in range(0, int(world.height) + 1, 2):
            _, ly = self.world_to_local(0.0, float(ym))
            py = self.map_y + ly
            pygame.draw.line(self.screen, config.COLOR_TEXT_MUTED, (x_base - 4, py), (x_base, py), 1)
            lbl = self.font_mono_xs.render(f"{ym}m", True, config.COLOR_TEXT_SUB)
            self.screen.blit(lbl, (x_base - 7 - lbl.get_width(), py - lbl.get_height() // 2))

    # -----------------------------------------------------------------------
    # Panel-local dynamic visuals (rays, A* path, trails, target, drift, robots)
    # -----------------------------------------------------------------------
    def _draw_planned_path(self, surf: pygame.Surface, robot: Robot, alpha: int = 240) -> None:
        """Draw the remaining A* planned path and active waypoint highlight."""
        if not robot.path_world or robot.waypoint_idx >= len(robot.path_world):
            return

        remaining = robot.path_world[robot.waypoint_idx:]
        pts = [self.world_to_local(robot.est_pose.x, robot.est_pose.y)] + [
            self.world_to_local(wx, wy) for wx, wy in remaining
        ]

        # Soft glow underlay + crisp vivid violet path line
        if len(pts) >= 2:
            pygame.draw.lines(surf, (*config.COLOR_PATH, max(40, alpha // 3)), False, pts, 6)
            pygame.draw.lines(surf, (*config.COLOR_PATH, alpha), False, pts, 3)

        # Waypoint dots along remaining path
        for pt in pts[1:]:
            _draw_aa_circle(surf, pt[0], pt[1], 3, fill_color=(*config.COLOR_PATH_NODE, alpha))

        # Active next waypoint highlight ring (amber gold)
        active_pt = pts[1]
        _draw_aa_circle(
            surf,
            active_pt[0],
            active_pt[1],
            6,
            fill_color=(*config.COLOR_ACTIVE_WP, 70),
            border_color=(*config.COLOR_ACTIVE_WP, alpha),
        )

    def _draw_sensor_rays(
        self,
        surf: pygame.Surface,
        origin_pose: Pose,
        rays: Sequence[RayMeasurement],
        ray_rgb: tuple[int, int, int],
    ) -> None:
        ox, oy = self.world_to_local(origin_pose.x, origin_pose.y)
        endpoints: list[tuple[int, int]] = []
        hit_points: list[tuple[int, int]] = []

        for ray in rays:
            angle = origin_pose.theta + ray.rel_angle
            ex_m = origin_pose.x + ray.distance * math.cos(angle)
            ey_m = origin_pose.y + ray.distance * math.sin(angle)
            ep = self.world_to_local(ex_m, ey_m)
            endpoints.append(ep)
            if ray.hit:
                hit_points.append(ep)

        if len(endpoints) >= 3:
            pygame.gfxdraw.filled_polygon(surf, endpoints, (ray_rgb[0], ray_rgb[1], ray_rgb[2], 30))

        for ep in endpoints:
            pygame.draw.line(surf, (ray_rgb[0], ray_rgb[1], ray_rgb[2], 95), (ox, oy), ep, 1)
        for hp in hit_points:
            _draw_aa_circle(surf, hp[0], hp[1], 3, fill_color=(*config.COLOR_RAY_HIT, 230))

    def _draw_goal_pulse(self, surf: pygame.Surface, world: TrueWorld, t_sec: float) -> None:
        gx, gy = self.world_to_local(*world.goal_xy)
        phase = (t_sec * 0.7) % 1.0
        radius = int(9 + phase * 11)
        alpha = int((1.0 - phase) * 140)
        _draw_aa_circle(surf, gx, gy, radius, border_color=(59, 130, 246, alpha))

    def _draw_fading_trail(
        self,
        surf: pygame.Surface,
        trail: list[tuple[float, float]],
        rgb: tuple[int, int, int],
        max_alpha: int,
        max_width: int,
    ) -> None:
        if len(trail) < 2:
            return
        pts = trail[-260:]
        m = len(pts)
        local_pts = [self.world_to_local(x, y) for x, y in pts]
        for i in range(m - 1):
            frac = (i + 1) / m
            alpha = int(20 + (max_alpha - 20) * (frac ** 1.4))
            width = max(1, max_width - 1) if frac < 0.6 else max_width
            pygame.draw.line(surf, (rgb[0], rgb[1], rgb[2], alpha), local_pts[i], local_pts[i + 1], width)

    def _draw_drift_connector(self, surf: pygame.Surface, true_pose: Pose, est_pose: Pose) -> None:
        if math.hypot(est_pose.x - true_pose.x, est_pose.y - true_pose.y) < 0.025:
            return
        p_true = self.world_to_local(true_pose.x, true_pose.y)
        p_est = self.world_to_local(est_pose.x, est_pose.y)
        _draw_dashed_line(surf, (*config.COLOR_DRIFT_LINE, 220), p_true, p_est, width=2, dash_len=5.0, gap_len=4.0)

    def _draw_target(
        self,
        surf: pygame.Surface,
        from_pose: Pose,
        target_xy: tuple[float, float],
        t_sec: float,
    ) -> None:
        rx, ry = self.world_to_local(from_pose.x, from_pose.y)
        tx, ty = self.world_to_local(target_xy[0], target_xy[1])
        _draw_dashed_line(
            surf,
            (245, 158, 11, 130),
            (rx, ry),
            (tx, ty),
            width=2,
            dash_len=7.0,
            gap_len=5.0,
            trim_start=10.0,
            trim_end=8.0,
        )
        pulse = int(9 + 3 * math.sin(t_sec * 5.0))
        _draw_aa_circle(surf, tx, ty, pulse, fill_color=(245, 158, 11, 38), border_color=(245, 158, 11, 215))
        _draw_aa_circle(surf, tx, ty, 3, fill_color=(245, 158, 11, 255))
        pygame.draw.line(surf, (245, 158, 11, 220), (tx - 11, ty), (tx - 4, ty), 2)
        pygame.draw.line(surf, (245, 158, 11, 220), (tx + 4, ty), (tx + 11, ty), 2)
        pygame.draw.line(surf, (245, 158, 11, 220), (tx, ty - 11), (tx, ty - 4), 2)
        pygame.draw.line(surf, (245, 158, 11, 220), (tx, ty + 4), (tx, ty + 11), 2)

    def _draw_true_robot(
        self,
        pose: Pose,
        v_l: float,
        v_r: float,
        collided: bool,
        panel_x: int,
    ) -> None:
        lx, ly = self.world_to_local(pose.x, pose.y)
        cx, cy = panel_x + lx, self.map_y + ly
        radius_px = max(6, int(round(config.ROBOT_RADIUS * config.SCALE)))

        cos_t = math.cos(pose.theta)
        sin_t = math.sin(pose.theta)
        perp_x, perp_y = -sin_t, cos_t

        shadow_surf = pygame.Surface((radius_px * 3, radius_px * 3), pygame.SRCALPHA)
        sc = (radius_px * 3) // 2
        _draw_aa_circle(shadow_surf, sc, sc, radius_px, fill_color=(15, 23, 42, 70))
        self.screen.blit(shadow_surf, (cx - sc + 2, cy - sc + 2))

        half_l = 0.5 * config.WHEELBASE_L
        wheel_half_len = 0.06
        for side, w_speed in ((1.0, v_l), (-1.0, v_r)):
            wx = pose.x + side * half_l * perp_x
            wy = pose.y + side * half_l * perp_y
            p1x, p1y = self.world_to_local(wx - wheel_half_len * cos_t, wy - wheel_half_len * sin_t)
            p2x, p2y = self.world_to_local(wx + wheel_half_len * cos_t, wy + wheel_half_len * sin_t)
            p1 = (panel_x + p1x, self.map_y + p1y)
            p2 = (panel_x + p2x, self.map_y + p2y)
            pygame.draw.line(self.screen, config.COLOR_WHEEL, p1, p2, 4)
            if abs(w_speed) > 0.05:
                accent = config.COLOR_ROBOT_HIGHLIGHT if w_speed > 0 else config.COLOR_ACCENT_AMBER
                pygame.draw.line(self.screen, accent, p1, p2, 2)

        body_col = config.COLOR_ROBOT_COLLIDE if collided else config.COLOR_ROBOT_TRUE
        outline_col = (153, 27, 27) if collided else config.COLOR_ROBOT_OUTLINE
        _draw_aa_circle(self.screen, cx, cy, radius_px, fill_color=body_col, border_color=outline_col)
        _draw_aa_circle(self.screen, cx, cy, radius_px - 1, border_color=outline_col)

        r = config.ROBOT_RADIUS
        pts_m = [
            (pose.x + r * 0.85 * cos_t, pose.y + r * 0.85 * sin_t),
            (pose.x - r * 0.28 * cos_t + r * 0.44 * perp_x, pose.y - r * 0.28 * sin_t + r * 0.44 * perp_y),
            (pose.x - r * 0.08 * cos_t, pose.y - r * 0.08 * sin_t),
            (pose.x - r * 0.28 * cos_t - r * 0.44 * perp_x, pose.y - r * 0.28 * sin_t - r * 0.44 * perp_y),
        ]
        poly = [(panel_x + self.world_to_local(px, py)[0], self.map_y + self.world_to_local(px, py)[1]) for px, py in pts_m]
        pygame.gfxdraw.filled_polygon(self.screen, poly, (255, 255, 255))
        pygame.gfxdraw.aapolygon(self.screen, poly, (255, 255, 255))

    def _draw_estimated_robot(
        self,
        est_pose: Pose,
        panel_x: int,
        solid_style: bool = False,
    ) -> None:
        lx, ly = self.world_to_local(est_pose.x, est_pose.y)
        cx, cy = panel_x + lx, self.map_y + ly
        radius_px = max(6, int(round(config.ROBOT_RADIUS * config.SCALE)))

        clip_rect = pygame.Rect(panel_x, self.map_y, self.map_w_px, self.map_h_px)
        prev_clip = self.screen.get_clip()
        self.screen.set_clip(clip_rect)

        ghost = pygame.Surface((radius_px * 3, radius_px * 3), pygame.SRCALPHA)
        gc = (radius_px * 3) // 2

        fill_alpha = 210 if solid_style else 70
        _draw_aa_circle(
            ghost,
            gc,
            gc,
            radius_px,
            fill_color=(56, 189, 248, fill_alpha),
            border_color=(14, 116, 144, 245),
        )
        _draw_aa_circle(ghost, gc, gc, radius_px - 1, border_color=(125, 211, 252, 245))

        cos_t = math.cos(est_pose.theta)
        sin_t = math.sin(est_pose.theta)
        tip = (
            int(round(gc + radius_px * 0.90 * cos_t)),
            int(round(gc - radius_px * 0.90 * sin_t)),
        )
        pygame.draw.line(ghost, (12, 74, 110, 250), (gc, gc), tip, 3)
        pygame.draw.line(ghost, (240, 249, 255, 255), (gc, gc), tip, 2)
        _draw_aa_circle(ghost, gc, gc, 2, fill_color=(240, 249, 255, 255))

        self.screen.blit(ghost, (cx - gc, cy - gc))
        self.screen.set_clip(prev_clip)

    # -----------------------------------------------------------------------
    # Bottom 4-Card Telemetry Dock
    # -----------------------------------------------------------------------
    def _draw_card(self, x: int, y: int, w: int, h: int, title: str) -> pygame.Rect:
        rect = pygame.Rect(x, y, w, h)
        pygame.draw.rect(self.screen, config.COLOR_CARD_BG, rect, border_radius=10)
        pygame.draw.rect(self.screen, config.COLOR_CARD_BORDER, rect, width=1, border_radius=10)
        t_surf = self.font_card_title.render(title, True, config.COLOR_TEXT_SUB)
        self.screen.blit(t_surf, (x + 12, y + 8))
        pygame.draw.line(self.screen, (32, 41, 56), (x + 12, y + 25), (x + w - 12, y + 25), 1)
        return rect

    def _draw_bottom_dock(
        self,
        robot: Robot,
        true_pose: Pose,
        v_l: float,
        v_r: float,
        noise_alpha: float,
        auto_mode: bool,
        show_rays: bool,
        collided: bool,
    ) -> None:
        gap = 10
        y = self.dock_y
        h = config.DOCK_HEIGHT
        w1 = 280
        w2 = 258
        w3 = 278
        w4 = self.dock_w - w1 - w2 - w3 - 3 * gap

        x1 = self.dock_x
        x2 = x1 + w1 + gap
        x3 = x2 + w2 + gap
        x4 = x3 + w3 + gap

        self._draw_card_odometry(x1, y, w1, h, true_pose, robot.est_pose, collided)
        self._draw_card_kinematics(x2, y, w2, h, v_l, v_r, noise_alpha)
        self._draw_card_map_planner(x3, y, w3, h, robot, auto_mode, show_rays, true_pose)
        self._draw_card_controls(x4, y, w4, h)

    def _draw_card_odometry(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        true_pose: Pose,
        est_pose: Pose,
        collided: bool,
    ) -> None:
        card = self._draw_card(x, y, w, h, "POSE & ODOMETRY  (R2)")

        self.screen.blit(self.font_micro.render("TRUE", True, config.COLOR_ROBOT_TRUE), (x + 48, card.top + 31))
        self.screen.blit(self.font_micro.render("EST", True, config.COLOR_ROBOT_EST), (x + 116, card.top + 31))

        rows = [
            ("X", f"{true_pose.x:5.2f}m", f"{est_pose.x:5.2f}m"),
            ("Y", f"{true_pose.y:5.2f}m", f"{est_pose.y:5.2f}m"),
            ("θ", f"{math.degrees(true_pose.theta):+5.1f}°", f"{math.degrees(est_pose.theta):+5.1f}°"),
        ]
        ry = card.top + 47
        for sym, tv, ev in rows:
            self.screen.blit(self.font_label_bold.render(sym, True, config.COLOR_TEXT_MUTED), (x + 12, ry))
            self.screen.blit(self.font_mono_sm.render(tv, True, config.COLOR_TEXT), (x + 30, ry))
            self.screen.blit(self.font_mono_sm.render(ev, True, config.COLOR_ROBOT_EST), (x + 98, ry))
            ry += 21

        comp_cx = x + w - 42
        comp_cy = card.top + 74
        comp_r = 27
        _draw_aa_circle(self.screen, comp_cx, comp_cy, comp_r, fill_color=(15, 20, 29), border_color=config.COLOR_CARD_BORDER)
        pygame.draw.line(self.screen, (34, 45, 62), (comp_cx - comp_r + 4, comp_cy), (comp_cx + comp_r - 4, comp_cy), 1)
        pygame.draw.line(self.screen, (34, 45, 62), (comp_cx, comp_cy - comp_r + 4), (comp_cx, comp_cy + comp_r - 4), 1)

        tx = comp_cx + int(round((comp_r - 6) * math.cos(true_pose.theta)))
        ty = comp_cy - int(round((comp_r - 6) * math.sin(true_pose.theta)))
        pygame.draw.line(
            self.screen,
            config.COLOR_ROBOT_COLLIDE if collided else config.COLOR_ROBOT_TRUE,
            (comp_cx, comp_cy),
            (tx, ty),
            3,
        )
        ex = comp_cx + int(round((comp_r - 7) * math.cos(est_pose.theta)))
        ey = comp_cy - int(round((comp_r - 7) * math.sin(est_pose.theta)))
        pygame.draw.line(self.screen, config.COLOR_ROBOT_EST, (comp_cx, comp_cy), (ex, ey), 2)
        _draw_aa_circle(self.screen, comp_cx, comp_cy, 3, fill_color=config.COLOR_TEXT)

        pos_err = math.hypot(est_pose.x - true_pose.x, est_pose.y - true_pose.y)
        self.peak_drift = max(self.peak_drift, pos_err)
        peak = self.font_micro.render(f"Peak {drift_label(self.peak_drift)}", True, config.COLOR_TEXT_SUB)
        self.screen.blit(peak, (x + w - 12 - peak.get_width(), card.top + 8))
        ang_err = math.degrees(wrap_angle(est_pose.theta - true_pose.theta))
        div_y = card.top + 120
        pygame.draw.line(self.screen, (32, 41, 56), (x + 12, div_y), (x + w - 12, div_y), 1)
        drift_col = config.COLOR_DRIFT_LINE if pos_err > 0.04 else config.COLOR_TEXT_SUB
        drift_s = self.font_mono_sm.render(f"Drift {drift_label(pos_err)} | Δθ {ang_err:+.2f}°", True, drift_col)
        self.screen.blit(drift_s, (x + 12, div_y + 9))

    def _draw_card_kinematics(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        v_l: float,
        v_r: float,
        noise_alpha: float,
    ) -> None:
        card = self._draw_card(x, y, w, h, "KINEMATICS & ENCODERS  (R1+R2)")
        self._draw_bipolar_bar(x + 12, card.top + 33, w - 24, "Left Wheel (vL)", v_l, config.V_MAX)
        self._draw_bipolar_bar(x + 12, card.top + 68, w - 24, "Right Wheel (vR)", v_r, config.V_MAX)

        v_lin = 0.5 * (v_r + v_l)
        omega = (v_r - v_l) / config.WHEELBASE_L
        self.screen.blit(
            self.font_mono_xs.render(f"v = {v_lin:+.2f} m/s", True, config.COLOR_ACCENT_BLUE),
            (x + 12, card.top + 104),
        )
        w_s = self.font_mono_xs.render(f"ω = {omega:+.2f} rad/s", True, config.COLOR_ACCENT_AMBER)
        self.screen.blit(w_s, (x + w - w_s.get_width() - 12, card.top + 104))

        div_y = card.top + 120
        pygame.draw.line(self.screen, (32, 41, 56), (x + 12, div_y), (x + w - 12, div_y), 1)
        self.screen.blit(self.font_label.render("Encoder Noise (α):", True, config.COLOR_TEXT_SUB), (x + 12, div_y + 9))
        if noise_alpha <= 0.0:
            n_s = self.font_mono_sm.render("0.00 IDEAL", True, config.COLOR_ROBOT_TRUE)
        else:
            n_col = config.COLOR_WARN if noise_alpha >= 0.18 else config.COLOR_ACCENT_AMBER
            n_s = self.font_mono_sm.render(f"{noise_alpha:.2f} ({int(round(noise_alpha * 100))}%)", True, n_col)
        self.screen.blit(n_s, (x + w - n_s.get_width() - 12, div_y + 9))

    def _draw_card_map_planner(
        self,
        x: int,
        y: int,
        w: int,
        h: int,
        robot: Robot,
        auto_mode: bool,
        show_rays: bool,
        true_pose: Pose,
    ) -> None:
        mode = f"EKF RAYS {robot.last_wall_count}" if robot.wall_correction else "ODOM ONLY"
        card = self._draw_card(x, y, w, h, f"MAP & A*  /  {mode}")
        stats = robot.get_map_stats()
        total = max(1, stats["total"])
        free_n = stats["free"]
        obs_n = stats["discovered_obs"]
        unk_n = stats["unknown"]

        # Compact stacked occupancy bar + counts
        bar_x = x + 12
        bar_y = card.top + 33
        bar_w = w - 24
        bar_h = 10
        pygame.draw.rect(self.screen, config.COLOR_MAP_UNKNOWN, pygame.Rect(bar_x, bar_y, bar_w, bar_h), border_radius=4)
        free_w = int(round(bar_w * (free_n / total)))
        obs_w = int(round(bar_w * (obs_n / total)))
        if free_w > 0:
            pygame.draw.rect(self.screen, config.COLOR_MAP_FREE, pygame.Rect(bar_x, bar_y, free_w, bar_h), border_radius=3)
        if obs_w > 0:
            pygame.draw.rect(
                self.screen,
                config.COLOR_MAP_OBS_SEEN,
                pygame.Rect(bar_x + free_w, bar_y, min(obs_w, bar_w - free_w), bar_h),
                border_radius=2,
            )
        pygame.draw.rect(self.screen, config.COLOR_CARD_BORDER, pygame.Rect(bar_x, bar_y, bar_w, bar_h), width=1, border_radius=4)

        counts_s = self.font_mono_xs.render(
            f"Free:{free_n:3d}  Obs:{obs_n:2d}  Unk:{unk_n:3d}",
            True,
            config.COLOR_TEXT_SUB,
        )
        self.screen.blit(counts_s, (x + 12, card.top + 48))

        ray_s = self.font_micro.render("RAYS" if show_rays else "NO RAYS", True, config.COLOR_ROBOT_TRUE if show_rays else config.COLOR_TEXT_MUTED)
        self.screen.blit(ray_s, (x + w - ray_s.get_width() - 12, card.top + 49))

        # Divider between R3 Map and R4 Planner telemetry
        div_y = card.top + 68
        pygame.draw.line(self.screen, (32, 41, 56), (x + 12, div_y), (x + w - 12, div_y), 1)

        # R4 Planner info
        mode_txt = "A* AUTO" if auto_mode else "MANUAL"
        mode_col = config.COLOR_PATH if auto_mode else config.COLOR_ACCENT_AMBER
        self.screen.blit(self.font_label_bold.render("Planner:", True, config.COLOR_TEXT_SUB), (x + 12, div_y + 7))
        self.screen.blit(self.font_mono_xs.render(mode_txt, True, mode_col), (x + 68, div_y + 8))

        rep_s = self.font_mono_xs.render(f"Replans: {robot.replan_count}", True, config.COLOR_TEXT)
        self.screen.blit(rep_s, (x + w - rep_s.get_width() - 12, div_y + 8))

        # Path length / status line
        if robot.status == "POSE_INVALID":
            p_txt, p_col = "Invalid pose: R or WASD then M", config.COLOR_WARN
        elif not auto_mode:
            p_txt, p_col = "Manual control", config.COLOR_TEXT_SUB
        elif robot.status == "SCAN_STOP":
            p_txt, p_col = "Step blocked by range scan", config.COLOR_ACCENT_AMBER
        elif robot.status == "NO_PATH":
            p_txt = "No path on current map"
            p_col = config.COLOR_WARN
        elif robot.status == "GOAL_REACHED":
            est_d, real_d = goal_distances(true_pose, robot)
            p_txt = f"G: est {est_d*100:.1f} / true {real_d*100:.1f} cm"
            p_col = config.COLOR_ACCENT_BLUE if real_d <= config.GOAL_TOLERANCE else config.COLOR_WARN
        elif robot.path_world:
            rem_wp = max(0, len(robot.path_world) - robot.waypoint_idx)
            rem_m = robot.get_remaining_path_length()
            p_txt = f"Path: {rem_wp} wp  ({rem_m:.2f} m left)"
            p_col = config.COLOR_PATH_NODE
        else:
            p_txt = "Path: none"
            p_col = config.COLOR_TEXT_MUTED

        self.screen.blit(self.font_mono_xs.render(p_txt, True, p_col), (x + 12, div_y + 30))

        # Last replan reason
        reason_s = self.font_label.render(f"Last: {robot.last_replan_reason}", True, config.COLOR_TEXT_SUB)
        self.screen.blit(reason_s, (x + 12, div_y + 52))

    def _draw_card_controls(self, x: int, y: int, w: int, h: int) -> None:
        card = self._draw_card(x, y, w, h, "CONTROLS")
        controls = [
            ("M / Click", "Auto A* / Custom target"),
            ("WASD", "Manual wheel override"),
            ("F", "Switch EKF / odometry + reset"),
            ("+ / - / 0", "Encoder noise / Ideal"),
            ("L / R / N", "Rays / Reset / New seed"),
            ("Space / Ent", "Pause / Step 1 tick"),
        ]
        cy = card.top + 29
        for key_txt, desc_txt in controls:
            ks = self.font_micro.render(key_txt, True, config.COLOR_TEXT)
            kw = max(22, ks.get_width() + 10)
            kr = pygame.Rect(x + 12, cy, kw, 17)
            pygame.draw.rect(self.screen, config.COLOR_KEYCAP_BG, kr, border_radius=4)
            pygame.draw.rect(self.screen, config.COLOR_KEYCAP_BORDER, kr, width=1, border_radius=4)
            self.screen.blit(ks, ks.get_rect(center=kr.center))

            self.screen.blit(self.font_label.render(desc_txt, True, config.COLOR_TEXT_SUB), (kr.right + 8, cy))
            cy += 20

    def _draw_bipolar_bar(
        self,
        x: int,
        y: int,
        w: int,
        label: str,
        value: float,
        max_val: float,
    ) -> None:
        self.screen.blit(self.font_label.render(label, True, config.COLOR_TEXT_SUB), (x, y))
        val_s = self.font_mono_xs.render(f"{value:+.2f} m/s", True, config.COLOR_TEXT)
        self.screen.blit(val_s, (x + w - val_s.get_width(), y + 1))

        bar_y = y + 17
        bar_h = 8
        track = pygame.Rect(x, bar_y, w, bar_h)
        pygame.draw.rect(self.screen, (15, 20, 29), track, border_radius=4)

        center_x = x + w // 2
        ratio = max(-1.0, min(1.0, value / max_val)) if max_val > 0 else 0.0
        fill_w = int(round(abs(ratio) * (w // 2 - 2)))
        if fill_w > 0:
            if ratio >= 0:
                fill_rect = pygame.Rect(center_x, bar_y + 1, fill_w, bar_h - 2)
                fill_col = config.COLOR_ROBOT_TRUE
            else:
                fill_rect = pygame.Rect(center_x - fill_w, bar_y + 1, fill_w, bar_h - 2)
                fill_col = config.COLOR_ACCENT_AMBER
            pygame.draw.rect(self.screen, fill_col, fill_rect, border_radius=3)

        pygame.draw.line(self.screen, config.COLOR_TEXT_MUTED, (center_x, bar_y - 1), (center_x, bar_y + bar_h + 1), 1)
        pygame.draw.rect(self.screen, config.COLOR_CARD_BORDER, track, width=1, border_radius=4)

    def close(self) -> None:
        pygame.quit()
