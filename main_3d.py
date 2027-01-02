"""3D Visualization of the Autonomous Delivery Robot (Ursina Engine / Panda3D).

Reuses 100% of our exact R1–R4 simulation modules (`config.py`, `kinematics.py`,
`world.py`, `planner.py`, `robot.py`) — ZERO duplicated physics or planning logic!

Coordinate mapping (2D physics metres -> 3D Ursina metres):
- 2D +X (right)    -> 3D +X
- 2D +Y (up/north) -> 3D +Z
- 3D +Y            -> vertical height above the floor (metres)
- 2D theta (CCW)   -> 3D rotation_y = -degrees(theta) (robot nose built along local +X)

Controls:
- Left/Right Drag (Orbit) : Rotate 3D camera around the building
- Mouse Scroll (Orbit)    : Zoom in / out
- C                       : Cycle Camera (Orbit 3D -> Chase Cam -> Robot POV -> Top-Down)
- M                       : Toggle Autonomous A* / Manual mode
- WASD / Arrows           : Manual wheel control (switches to Manual mode)
- + / - / 0               : Adjust encoder noise alpha / toggle ideal (0.00)
- L                       : Toggle 3D LiDAR rays
- F                       : Switch between wall EKF and encoders, restart the same trial
- R / N                   : Reset / New random seed
- Space / Enter           : Pause-Resume / Single-step 1 tick while paused
- Esc                     : Quit

Run:
    .\\.venv\\Scripts\\python.exe main_3d.py --seed 42 --noise 0.01
"""

from __future__ import annotations

import argparse
import math
import random

from PIL import Image, ImageDraw
from ursina import (
    AmbientLight,
    Color,
    Cylinder,
    DirectionalLight,
    Entity,
    Mesh,
    Text,
    Texture,
    Ursina,
    Vec3,
    camera,
    color,
    destroy,
    held_keys,
    mouse,
    time,
    window,
)
from ursina.shaders import basic_lighting_shader

import config
from kinematics import wrap_angle
from robot import Robot
from simulation import advance, drift_label, goal_distances
from world import TrueWorld


# ---------------------------------------------------------------------------
# Color helpers (Ursina 9 uses 0..1 float RGBA; rgba32 uses 0..255 ints)
# ---------------------------------------------------------------------------
def rgb(r: int, g: int, b: int, a: int = 255) -> Color:
    return color.rgba32(r, g, b, a)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Delivery Robot — 3D Ursina Viewer")
    parser.add_argument("--seed", type=int, default=config.DEFAULT_SEED, help="Random seed (default: 42)")
    parser.add_argument(
        "--noise",
        type=float,
        default=config.ENCODER_NOISE_DEFAULT,
        help="Wheel encoder noise alpha (default: 0.01; 0 for ideal)",
    )
    parser.add_argument("--odometry-only", action="store_true", help="Use wheel odometry without the wall EKF")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# Procedural Crisp 2D Textures (Architectural Floor + Live Robot Occupancy Map)
# ---------------------------------------------------------------------------
def build_floor_texture(cols: int, rows: int, cell_px: int = 48) -> Texture:
    """Create a crisp tiled architectural floor texture with 0.5m minor & 1.0m major grid."""
    w_px = cols * cell_px
    h_px = rows * cell_px
    img = Image.new("RGBA", (w_px, h_px), (238, 243, 249, 255))
    draw = ImageDraw.Draw(img)

    # Subtle alternating checkerboard floor tiles
    for r in range(rows):
        for c in range(cols):
            if (r + c) % 2 == 1:
                x0, y0 = c * cell_px, r * cell_px
                draw.rectangle([x0, y0, x0 + cell_px - 1, y0 + cell_px - 1], fill=(231, 237, 245, 255))

    # Crisp minor (0.5 m) & major (1.0 m) architectural lines
    for c in range(cols + 1):
        x = min(w_px - 1, c * cell_px)
        is_major = (c % 2 == 0)
        draw.line([(x, 0), (x, h_px)], fill=(188, 200, 216, 255) if is_major else (214, 222, 233, 255), width=2 if is_major else 1)
    for r in range(rows + 1):
        y = min(h_px - 1, r * cell_px)
        is_major = (r % 2 == 0)
        draw.line([(0, y), (w_px, y)], fill=(188, 200, 216, 255) if is_major else (214, 222, 233, 255), width=2 if is_major else 1)

    return Texture(img)


def render_robot_minimap_image(world: TrueWorld, robot: Robot, cell_px: int = 12,
                               show_path: bool = True) -> Image.Image:
    """Render Robot's 3-state Occupancy Grid + A* path + est_pose as a crisp RGBA PIL image."""
    w_px = robot.cols * cell_px
    h_px = robot.rows * cell_px
    img = Image.new("RGBA", (w_px, h_px), (44, 54, 72, 255))
    draw = ImageDraw.Draw(img)

    grid = robot.robot_map
    walls = robot.known_walls

    # 1. Occupancy grid cells (UNKNOWN / FREE / WALL / DISCOVERED OBSTACLE)
    for row in range(robot.rows):
        y0 = (robot.rows - 1 - row) * cell_px
        y1 = y0 + cell_px - 1
        for col in range(robot.cols):
            x0 = col * cell_px
            x1 = x0 + cell_px - 1
            state = int(grid[row, col])
            if walls[row, col] == 1:
                draw.rectangle([x0, y0, x1, y1], fill=(24, 33, 48, 255))
            elif state == config.CELL_UNKNOWN:
                draw.rectangle([x0, y0, x1, y1], fill=(44, 54, 72, 255), outline=(58, 70, 92, 255))
            elif state == config.CELL_FREE:
                draw.rectangle([x0, y0, x1, y1], fill=(238, 243, 249, 255), outline=(218, 226, 236, 255))
            else:
                draw.rectangle([x0, y0, x1, y1], fill=(238, 243, 249, 255))
                draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=(224, 88, 68, 255))

    def m_to_px(xm: float, ym: float) -> tuple[float, float]:
        return (xm / config.CELL_SIZE) * cell_px, (robot.rows - ym / config.CELL_SIZE) * cell_px

    # 2. Start S and Goal G pads
    for cell, outline_c in ((world.start_cell, (16, 185, 129, 255)), (world.goal_cell, (59, 130, 246, 255))):
        cx, cy = cell
        x0 = cx * cell_px + 2
        y0 = (robot.rows - 1 - cy) * cell_px + 2
        draw.rectangle([x0, y0, x0 + cell_px - 5, y0 + cell_px - 5], outline=outline_c, width=2)

    # 3. Remaining A* planned path (vivid violet)
    if show_path and robot.path_world and robot.waypoint_idx < len(robot.path_world):
        pts = [m_to_px(robot.est_pose.x, robot.est_pose.y)] + [
            m_to_px(wx, wy) for wx, wy in robot.path_world[robot.waypoint_idx:]
        ]
        if len(pts) >= 2:
            draw.line(pts, fill=(168, 85, 247, 255), width=2)

    # 4. Robot estimated pose (cyan dot + white heading pointer)
    rx, ry = m_to_px(robot.est_pose.x, robot.est_pose.y)
    r_dot = max(3, int(cell_px * 0.35))
    draw.ellipse([rx - r_dot, ry - r_dot, rx + r_dot, ry + r_dot], fill=(56, 189, 248, 255), outline=(12, 74, 110, 255))
    hx = rx + r_dot * 1.9 * math.cos(robot.est_pose.theta)
    hy = ry - r_dot * 1.9 * math.sin(robot.est_pose.theta)
    draw.line([(rx, ry), (hx, hy)], fill=(255, 255, 255, 255), width=2)

    return img


# ---------------------------------------------------------------------------
# Main 3D Simulation Application
# ---------------------------------------------------------------------------
class DeliveryRobot3DApp:
    CAMERA_MODES = ("ORBIT 3D", "CHASE CAM", "ROBOT POV", "TOP-DOWN 3D")
    MINIMAP_INTERVAL = 4  # simulation ticks per refresh while driving

    def __init__(self, seed: int, noise_alpha: float, wall_correction: bool = True) -> None:
        self.seed = seed
        self.noise_alpha = max(0.0, min(config.ENCODER_NOISE_MAX, noise_alpha))
        self.saved_noise = self.noise_alpha if self.noise_alpha > 0.0 else config.ENCODER_NOISE_DEFAULT

        self.auto_mode = True
        self.show_rays = True
        self.paused = False
        self.step_once = False
        self.cam_idx = 0

        # Orbit camera spherical parameters framed cleanly clear of top HUD cards
        self.orbit_target = Vec3(config.WORLD_W * 0.50, 0.2, config.WORLD_H * 0.58)
        self.orbit_yaw = 10.0       # slight 3/4 architectural angle for rich 3D depth
        self.orbit_pitch = 48.0     # degrees above horizontal
        self.orbit_dist = 18.2      # metres

        # Fixed-timestep physics accumulator (exact DT = 0.02s!)
        self.sim_accum = 0.0
        self.anim_time = 0.0
        self.peak_drift = 0.0
        self._minimap_ticks = 0

        # Simulation state (reuses TrueWorld & Robot untouched!)
        self.world = TrueWorld(seed=self.seed)
        self.true_pose = self.world.get_start_pose()
        self.robot = Robot(
            start_pose=self.true_pose,
            goal_cell=self.world.goal_cell,
            known_walls=self.world.get_known_walls(),
            wall_correction=wall_correction,
        )
        self.last_v_l = 0.0
        self.last_v_r = 0.0
        self.collided = False
        self.rays = self.world.cast_rays(self.true_pose)
        self.true_trail: list[tuple[float, float]] = [(self.true_pose.x, self.true_pose.y)]
        self.est_trail: list[tuple[float, float]] = [(self.robot.est_pose.x, self.robot.est_pose.y)]

        # 3D scene entity holders
        self.floor_texture = build_floor_texture(self.world.cols, self.world.rows)
        self.static_world_entities: list[Entity] = []
        self.ray_mesh_entity: Entity | None = None
        self.ray_hit_dots: list[Entity] = []
        self.path_mesh_entity: Entity | None = None
        self.path_node_dots: list[Entity] = []
        self.true_trail_entity: Entity | None = None
        self.est_trail_entity: Entity | None = None
        self.drift_line_entity: Entity | None = None

        self._setup_lighting_and_backdrop()
        self._build_3d_floor_and_world()
        self._build_3d_robots()
        self._build_dynamic_overlay_entities()
        self._build_hud()
        self._update_camera(dt_real=1.0)
        self._update_hud(refresh_minimap=True)

    # -----------------------------------------------------------------------
    # 1. Lighting & Studio Backdrop
    # -----------------------------------------------------------------------
    def _setup_lighting_and_backdrop(self) -> None:
        window.title = "Delivery Robot Studio 3D — Autonomous Navigation (R1–R4)"
        window.color = rgb(13, 18, 28)
        window.borderless = False
        if getattr(window, "fps_counter", None) is not None:
            window.fps_counter.enabled = False
        if getattr(window, "exit_button", None) is not None:
            window.exit_button.visible = False

        sun = DirectionalLight()
        sun.look_at(Vec3(1.0, -1.8, 1.2))
        sun.color = color.rgba(1.0, 0.98, 0.94, 1.0)

        fill = DirectionalLight()
        fill.look_at(Vec3(-1.2, -0.8, -1.0))
        fill.color = color.rgba(0.32, 0.42, 0.58, 1.0)

        AmbientLight(color=color.rgba(0.44, 0.48, 0.56, 1.0))

    # -----------------------------------------------------------------------
    # 2. 3D Building: Architectural Floor, Walls, Delivery Crates, S & G
    # -----------------------------------------------------------------------
    def _clear_static_world(self) -> None:
        for ent in self.static_world_entities:
            destroy(ent)
        self.static_world_entities.clear()

    def _build_3d_floor_and_world(self) -> None:
        self._clear_static_world()
        w = self.world
        cs = config.CELL_SIZE

        # Dark architectural plinth base under the building
        plinth = Entity(
            model="cube",
            position=(w.width * 0.5, -0.12, w.height * 0.5),
            scale=(w.width + 0.45, 0.22, w.height + 0.45),
            color=rgb(20, 27, 40),
            shader=basic_lighting_shader,
        )
        self.static_world_entities.append(plinth)

        # Crisp textured architectural floor plane (rotated flat on XZ)
        floor = Entity(
            model="plane",
            position=(w.width * 0.5, 0.0, w.height * 0.5),
            scale=(w.width, 1.0, w.height),
            texture=self.floor_texture,
            shader=basic_lighting_shader,
        )
        self.static_world_entities.append(floor)

        # 3D Known Building Walls (dark slate + crisp top bevel trim)
        wall_h = 0.62
        for row in range(w.rows):
            for col in range(w.cols):
                if w.wall_grid[row, col] == 1:
                    cx = (col + 0.5) * cs
                    cz = (row + 0.5) * cs
                    wall_body = Entity(
                        model="cube",
                        position=(cx, wall_h * 0.5, cz),
                        scale=(cs, wall_h, cs),
                        color=rgb(38, 50, 70),
                        shader=basic_lighting_shader,
                    )
                    wall_cap = Entity(
                        model="cube",
                        position=(cx, wall_h + 0.015, cz),
                        scale=(cs * 0.99, 0.03, cs * 0.99),
                        color=rgb(66, 84, 112),
                        shader=basic_lighting_shader,
                    )
                    self.static_world_entities.extend([wall_body, wall_cap])

        # 3D Random Delivery Crates (warm wooden crates with dark strap band)
        crate_h = 0.38
        for row in range(w.rows):
            for col in range(w.cols):
                if w.obstacle_grid[row, col] == 1:
                    cx = (col + 0.5) * cs
                    cz = (row + 0.5) * cs
                    crate = Entity(
                        model="cube",
                        position=(cx, crate_h * 0.5, cz),
                        scale=(cs * 0.84, crate_h, cs * 0.84),
                        color=rgb(212, 110, 62),
                        shader=basic_lighting_shader,
                    )
                    crate_top = Entity(
                        model="cube",
                        position=(cx, crate_h + 0.012, cz),
                        scale=(cs * 0.72, 0.024, cs * 0.72),
                        color=rgb(236, 148, 98),
                        shader=basic_lighting_shader,
                    )
                    crate_band = Entity(
                        model="cube",
                        position=(cx, crate_h * 0.5, cz),
                        scale=(cs * 0.87, 0.055, cs * 0.87),
                        color=rgb(142, 62, 32),
                        shader=basic_lighting_shader,
                    )
                    self.static_world_entities.extend([crate, crate_top, crate_band])

        # Start S glowing emerald pad
        sx, sz = w.start_xy
        s_pad = Entity(
            model="cube",
            position=(sx, 0.012, sz),
            scale=(cs * 0.86, 0.024, cs * 0.86),
            color=rgb(16, 185, 129),
            shader=basic_lighting_shader,
        )
        self.static_world_entities.append(s_pad)

        # Goal G glowing cobalt pad + levitating holographic beacon ring
        gx, gz = w.goal_xy
        g_pad = Entity(
            model="cube",
            position=(gx, 0.012, gz),
            scale=(cs * 0.86, 0.024, cs * 0.86),
            color=rgb(59, 130, 246),
            shader=basic_lighting_shader,
        )
        self.goal_beacon = Entity(
            model=Cylinder(resolution=24, radius=0.20, start=0, height=0.05, direction=(0, 1, 0)),
            position=(gx, 0.45, gz),
            color=rgb(56, 189, 248, 175),
        )
        self.goal_pillar = Entity(
            model=Cylinder(resolution=16, radius=0.024, start=0, height=0.45, direction=(0, 1, 0)),
            position=(gx, 0.02, gz),
            color=rgb(96, 165, 250, 125),
        )
        self.static_world_entities.extend([g_pad, self.goal_beacon, self.goal_pillar])

    # -----------------------------------------------------------------------
    # 3. Articulated 3D True Robot + 3D Cyan Ghost Estimated Robot
    # -----------------------------------------------------------------------
    def _build_3d_robots(self) -> None:
        r = config.ROBOT_RADIUS
        half_l = config.WHEELBASE_L * 0.5

        # --- TRUE ROBOT (built with nose pointing along local +X) ---
        self.true_robot_root = Entity(position=(self.true_pose.x, 0.0, self.true_pose.y))

        self.true_chassis = Entity(
            parent=self.true_robot_root,
            model=Cylinder(resolution=28, radius=r, start=0.02, height=0.10, direction=(0, 1, 0)),
            color=rgb(16, 185, 129),
            shader=basic_lighting_shader,
        )
        Entity(
            parent=self.true_robot_root,
            model=Cylinder(resolution=28, radius=r * 0.82, start=0.12, height=0.02, direction=(0, 1, 0)),
            color=rgb(24, 34, 48),
            shader=basic_lighting_shader,
        )
        # Spinning 3D LiDAR turret
        self.lidar_turret = Entity(parent=self.true_robot_root, position=(0.0, 0.14, 0.0))
        Entity(
            parent=self.lidar_turret,
            model=Cylinder(resolution=20, radius=0.055, start=0.0, height=0.045, direction=(0, 1, 0)),
            color=rgb(45, 58, 78),
            shader=basic_lighting_shader,
        )
        Entity(
            parent=self.lidar_turret,
            model="cube",
            position=(0.045, 0.022, 0.0),
            scale=(0.03, 0.018, 0.022),
            color=rgb(52, 211, 153),
        )
        # Directional nose visor (+X)
        Entity(
            parent=self.true_robot_root,
            model="cube",
            position=(r * 0.72, 0.085, 0.0),
            scale=(0.09, 0.045, 0.11),
            color=rgb(248, 250, 252),
        )

        # Left (+Z) and Right (-Z) physical 3D wheels with spinning spokes
        wheel_r = 0.06
        wheel_w = 0.038
        self.left_wheel = Entity(parent=self.true_robot_root, position=(0.0, wheel_r, half_l))
        self.right_wheel = Entity(parent=self.true_robot_root, position=(0.0, wheel_r, -half_l))
        for wh in (self.left_wheel, self.right_wheel):
            Entity(
                parent=wh,
                model=Cylinder(resolution=18, radius=wheel_r, start=-wheel_w * 0.5, height=wheel_w, direction=(0, 0, 1)),
                color=rgb(20, 24, 32),
                shader=basic_lighting_shader,
            )
            Entity(
                parent=wh,
                model="cube",
                scale=(wheel_r * 1.45, 0.014, wheel_w + 0.008),
                color=rgb(226, 232, 240),
            )

        # --- ESTIMATED ROBOT GHOST (R2 Odometry Belief — translucent cyan) ---
        self.est_robot_root = Entity(position=(self.robot.est_pose.x, 0.0, self.robot.est_pose.y))
        Entity(
            parent=self.est_robot_root,
            model=Cylinder(resolution=24, radius=r * 1.04, start=0.015, height=0.125, direction=(0, 1, 0)),
            color=rgb(56, 189, 248, 105),
        )
        Entity(
            parent=self.est_robot_root,
            model="cube",
            position=(r * 0.78, 0.145, 0.0),
            scale=(0.14, 0.02, 0.05),
            color=rgb(186, 230, 253, 225),
        )

    # -----------------------------------------------------------------------
    # 4. Dynamic 3D Visuals: Laser Rays, A* Path Ribbon, Trails, Drift Beam
    # -----------------------------------------------------------------------
    def _build_dynamic_overlay_entities(self) -> None:
        self.ray_hit_dots = [
            Entity(model="sphere", scale=0.055, color=rgb(251, 146, 60), enabled=False)
            for _ in range(config.SENSOR_NUM_RAYS)
        ]
        self.active_wp_orb = Entity(model="sphere", scale=0.13, color=rgb(250, 204, 21), enabled=False)

    def _update_3d_overlays(self) -> None:
        # 1. Sync True & Estimated 3D robot transforms
        self.true_robot_root.position = Vec3(self.true_pose.x, 0.0, self.true_pose.y)
        self.true_robot_root.rotation_y = -math.degrees(self.true_pose.theta)
        self.true_chassis.color = rgb(239, 68, 68) if self.collided else rgb(16, 185, 129)

        self.est_robot_root.position = Vec3(self.robot.est_pose.x, 0.0, self.robot.est_pose.y)
        self.est_robot_root.rotation_y = -math.degrees(self.robot.est_pose.theta)

        if not self.paused:
            self.lidar_turret.rotation_y += 220.0 * time.dt
            wheel_r = 0.06
            self.left_wheel.rotation_z -= math.degrees((self.last_v_l / wheel_r) * time.dt)
            self.right_wheel.rotation_z -= math.degrees((self.last_v_r / wheel_r) * time.dt)
        self.goal_beacon.y = 0.42 + 0.07 * math.sin(self.anim_time * 3.0)
        self.goal_beacon.rotation_y += 50.0 * time.dt

        # 2. 3D Laser Rays (retracing origin->end->origin keeps 1 clean star draw call!)
        if self.ray_mesh_entity is not None:
            destroy(self.ray_mesh_entity)
            self.ray_mesh_entity = None

        if self.show_rays and self.rays:
            y_ray = 0.165
            ox, oz = self.true_pose.x, self.true_pose.y
            origin_v = Vec3(ox, y_ray, oz)
            verts: list[Vec3] = [origin_v]
            for idx, ray in enumerate(self.rays):
                angle = self.true_pose.theta + ray.rel_angle
                ex = ox + ray.distance * math.cos(angle)
                ez = oz + ray.distance * math.sin(angle)
                verts.append(Vec3(ex, y_ray, ez))
                verts.append(origin_v)
                if idx < len(self.ray_hit_dots):
                    dot = self.ray_hit_dots[idx]
                    if ray.hit:
                        dot.position = Vec3(ex, y_ray, ez)
                        dot.enabled = True
                    else:
                        dot.enabled = False
            self.ray_mesh_entity = Entity(
                model=Mesh(vertices=verts, mode="line", thickness=1.5),
                color=rgb(52, 211, 153, 145),
            )
        else:
            for dot in self.ray_hit_dots:
                dot.enabled = False

        # 3. 3D Pink Drift Connector beam
        if self.drift_line_entity is not None:
            destroy(self.drift_line_entity)
            self.drift_line_entity = None
        drift_m = math.hypot(self.robot.est_pose.x - self.true_pose.x, self.robot.est_pose.y - self.true_pose.y)
        if drift_m > 0.03:
            self.drift_line_entity = Entity(
                model=Mesh(
                    vertices=[
                        Vec3(self.true_pose.x, 0.18, self.true_pose.y),
                        Vec3(self.robot.est_pose.x, 0.18, self.robot.est_pose.y),
                    ],
                    mode="line",
                    thickness=3,
                ),
                color=rgb(244, 114, 182),
            )

        # 4. 3D Glowing Violet A* Planned Path
        if self.path_mesh_entity is not None:
            destroy(self.path_mesh_entity)
            self.path_mesh_entity = None
        for nd in self.path_node_dots:
            destroy(nd)
        self.path_node_dots.clear()

        if self.auto_mode and self.robot.path_world and self.robot.waypoint_idx < len(self.robot.path_world):
            y_path = 0.055
            rem = self.robot.path_world[self.robot.waypoint_idx:]
            pts = [Vec3(self.robot.est_pose.x, y_path, self.robot.est_pose.y)] + [
                Vec3(wx, y_path, wy) for wx, wy in rem
            ]
            if len(pts) >= 2:
                self.path_mesh_entity = Entity(
                    model=Mesh(vertices=pts, mode="line", thickness=3.5),
                    color=rgb(168, 85, 247),
                )
            for p in pts[1:]:
                self.path_node_dots.append(
                    Entity(model="sphere", position=p, scale=0.065, color=rgb(216, 180, 254))
                )
            self.active_wp_orb.position = Vec3(pts[1].x, 0.09 + 0.03 * math.sin(self.anim_time * 5.0), pts[1].z)
            self.active_wp_orb.enabled = True
        else:
            self.active_wp_orb.enabled = False

        # 5. 3D Floor Trails (clean continuous polylines)
        self._rebuild_trail_mesh()

    def _rebuild_trail_mesh(self) -> None:
        if self.true_trail_entity is not None:
            destroy(self.true_trail_entity)
            self.true_trail_entity = None
        if self.est_trail_entity is not None:
            destroy(self.est_trail_entity)
            self.est_trail_entity = None

        if len(self.true_trail) >= 2:
            verts = [Vec3(x, 0.022, y) for x, y in self.true_trail[-300:]]
            self.true_trail_entity = Entity(
                model=Mesh(vertices=verts, mode="line", thickness=2.5),
                color=rgb(16, 185, 129, 210),
            )

        if len(self.est_trail) >= 2:
            verts = [Vec3(x, 0.028, y) for x, y in self.est_trail[-300:]]
            self.est_trail_entity = Entity(
                model=Mesh(vertices=verts, mode="line", thickness=2.0),
                color=rgb(56, 189, 248, 185),
            )

    # -----------------------------------------------------------------------
    # 5. Glassmorphic HUD + Live Top-Right 2D Robot Occupancy Map Mini-Map
    #    Anchored cleanly to window.top_left / window.top_right / window.bottom_left!
    # -----------------------------------------------------------------------
    def _build_hud(self) -> None:
        tl = window.top_left
        tr = window.top_right
        bl = window.bottom_left

        # Top-Left: Telemetry Card (snug height so maximum 3D viewport stays visible)
        Entity(
            parent=camera.ui,
            model="quad",
            color=rgb(15, 21, 32, 222),
            scale=(0.49, 0.242),
            origin=(-0.5, 0.5),
            position=(tl.x + 0.018, tl.y - 0.018, 0.1),
        )
        self.hud_header = Text(
            text="DELIVERY ROBOT STUDIO 3D",
            position=(tl.x + 0.030, tl.y - 0.030),
            scale=0.92,
            color=rgb(52, 211, 153),
        )
        self.hud_telemetry = Text(
            text="",
            use_tags=False,  # Preserve the '<' in measurements such as '<0.1 mm'.
            position=(tl.x + 0.030, tl.y - 0.064),
            scale=0.70,
            color=rgb(218, 228, 240),
            line_height=1.20,
        )

        # Bottom-Left: Controls Strip
        Entity(
            parent=camera.ui,
            model="quad",
            color=rgb(15, 21, 32, 212),
            scale=(1.28, 0.046),
            origin=(-0.5, -0.5),
            position=(bl.x + 0.018, bl.y + 0.015, 0.1),
        )
        Text(
            text="[Drag/Scroll] Orbit  |  [C] Camera  |  [M] Auto  |  [WASD] Drive  |  [+/-/0] Noise  |  [F] EKF + reset  |  [L] Rays  |  [R/N] Reset/Seed  |  [Space/Enter] Pause/Step",
            position=(bl.x + 0.028, bl.y + 0.045),
            scale=0.64,
            color=rgb(178, 192, 212),
        )

        # Top-Right: Live 2D ROBOT'S OCCUPANCY MAP Mini-Map Card
        card_w, card_h = 0.41, 0.385
        Entity(
            parent=camera.ui,
            model="quad",
            color=rgb(15, 21, 32, 225),
            scale=(card_w, card_h),
            origin=(0.5, 0.5),
            position=(tr.x - 0.018, tr.y - 0.018, 0.1),
        )
        self.minimap_title = Text(
            text="ROBOT'S MAP  (R3+R4)",
            position=(tr.x - card_w - 0.002, tr.y - 0.030),
            scale=0.78,
            color=rgb(56, 189, 248),
        )
        self.minimap_quad = Entity(
            parent=camera.ui,
            model="quad",
            scale=(0.375, 0.300),
            position=(tr.x - 0.018 - card_w * 0.5, tr.y - 0.210, 0.0),
        )
        self.minimap_footer = Text(
            text="",
            position=(tr.x - card_w - 0.002, tr.y - card_h + 0.006),
            scale=0.64,
            color=rgb(190, 204, 222),
        )

    def _update_hud(self, refresh_minimap: bool = False) -> None:
        pos_err = math.hypot(self.robot.est_pose.x - self.true_pose.x, self.robot.est_pose.y - self.true_pose.y)
        ang_err = math.degrees(wrap_angle(self.robot.est_pose.theta - self.true_pose.theta))

        if self.paused:
            status = "PAUSED"
        elif self.robot.status == "POSE_INVALID":
            status = "INVALID POSE"
        elif not self.auto_mode:
            status = "MANUAL"
        elif self.collided and self.robot.status == "NAVIGATING":
            status = "COLLISION!"
        else:
            status = "ARRIVED (est.)" if self.robot.status == "GOAL_REACHED" else self.robot.status

        noise_str = "0.00 (IDEAL)" if self.noise_alpha <= 0.0 else f"{self.noise_alpha:.2f} ({int(round(self.noise_alpha * 100))}%)"
        if self.robot.status == "POSE_INVALID":
            path_str = "Bad pose - R or WASD then M"
        elif not self.auto_mode:
            path_str = "Manual"
        elif self.robot.status == "SCAN_STOP":
            path_str = "Step blocked by scan"
        elif self.robot.status == "NO_PATH":
            path_str = "No path on map"
        else:
            path_str = f"{self.robot.get_remaining_path_length():.2f} m"

        est_d, real_d = goal_distances(self.true_pose, self.robot)
        mode = f"EKF rays {self.robot.last_wall_count}" if self.robot.wall_correction else "odo only"
        self.hud_telemetry.text = (
            f"SEED #{self.seed}   |   STATUS: {status}\n"
            f"Camera: {self.CAMERA_MODES[self.cam_idx]}   |   Noise: {noise_str} [{mode}]\n"
            f"True : ({self.true_pose.x:4.2f}m, {self.true_pose.y:4.2f}m, {math.degrees(self.true_pose.theta):+5.1f} deg)\n"
            f"Est  : ({self.robot.est_pose.x:4.2f}m, {self.robot.est_pose.y:4.2f}m, {math.degrees(self.robot.est_pose.theta):+5.1f} deg)\n"
            f"Drift: {drift_label(pos_err)}  |  Peak: {drift_label(self.peak_drift)}  |  dTheta: {ang_err:+.2f} deg\n"
            f"Wheels: vL={self.last_v_l:+.2f}   vR={self.last_v_r:+.2f} m/s\n"
            f"A* Path: {path_str}   |   Replans: {self.robot.replan_count}\n"
            f"To G: est {est_d:.3f} m  |  true {real_d:.3f} m"
        )

        if not refresh_minimap:
            return
        self._minimap_ticks = 0
        stats = self.robot.get_map_stats()
        total = max(1, stats["total"])
        explored_pct = 100.0 * (stats["free"] + stats["discovered_obs"]) / total
        self.minimap_footer.text = (
            f"Explored: {explored_pct:3.0f}%  |  Free:{stats['free']}  Obs:{stats['discovered_obs']}  Unk:{stats['unknown']}"
        )

        img = render_robot_minimap_image(self.world, self.robot, show_path=self.auto_mode)
        self.minimap_quad.texture = Texture(img, filtering=None)

    # -----------------------------------------------------------------------
    # 6. Camera Rig (Orbit / Chase / Robot POV / Top-Down)
    # -----------------------------------------------------------------------
    def _update_camera(self, dt_real: float) -> None:
        mode = self.CAMERA_MODES[self.cam_idx]

        if mode == "ORBIT 3D":
            if mouse.left or mouse.right:
                self.orbit_yaw += mouse.velocity[0] * 180.0
                self.orbit_pitch = max(15.0, min(85.0, self.orbit_pitch - mouse.velocity[1] * 140.0))
            yaw_r = math.radians(self.orbit_yaw)
            pitch_r = math.radians(self.orbit_pitch)
            horiz = self.orbit_dist * math.cos(pitch_r)
            cx = self.orbit_target.x + horiz * math.sin(yaw_r)
            cy = self.orbit_target.y + self.orbit_dist * math.sin(pitch_r)
            cz = self.orbit_target.z - horiz * math.cos(yaw_r)
            camera.position = Vec3(cx, cy, cz)
            camera.look_at(self.orbit_target)

        elif mode == "CHASE CAM":
            cos_t = math.cos(self.true_pose.theta)
            sin_t = math.sin(self.true_pose.theta)
            desired_pos = Vec3(
                self.true_pose.x - 2.2 * cos_t,
                1.85,
                self.true_pose.y - 2.2 * sin_t,
            )
            lerp_t = min(1.0, dt_real * 5.0)
            camera.position = camera.position + (desired_pos - camera.position) * lerp_t
            camera.look_at(Vec3(self.true_pose.x + 0.8 * cos_t, 0.18, self.true_pose.y + 0.8 * sin_t))

        elif mode == "ROBOT POV":
            cos_t = math.cos(self.true_pose.theta)
            sin_t = math.sin(self.true_pose.theta)
            camera.position = Vec3(self.true_pose.x + 0.05 * cos_t, 0.28, self.true_pose.y + 0.05 * sin_t)
            camera.look_at(Vec3(self.true_pose.x + 2.5 * cos_t, 0.18, self.true_pose.y + 2.5 * sin_t))

        elif mode == "TOP-DOWN 3D":
            center = Vec3(config.WORLD_W * 0.5, 0.0, config.WORLD_H * 0.5)
            camera.position = Vec3(center.x, 15.8, center.z - 0.15)
            camera.look_at(center)

    # -----------------------------------------------------------------------
    # 7. Episode Reset, Keyboard Input & 1-Tick Simulation Step
    # -----------------------------------------------------------------------
    def reset_episode(self, new_seed: int | None = None) -> None:
        if new_seed is not None:
            self.seed = new_seed
            self.world = TrueWorld(seed=self.seed)
            self._build_3d_floor_and_world()
        else:
            self.world.reset_encoder_rng()

        self.true_pose = self.world.get_start_pose()
        self.step_once = False
        self.sim_accum = 0.0
        self.peak_drift = 0.0
        self.robot.reset(
            start_pose=self.true_pose,
            goal_cell=self.world.goal_cell,
            known_walls=self.world.get_known_walls(),
        )
        self.auto_mode = True
        self.last_v_l = 0.0
        self.last_v_r = 0.0
        self.collided = False
        self.rays = self.world.cast_rays(self.true_pose)
        self.true_trail = [(self.true_pose.x, self.true_pose.y)]
        self.est_trail = [(self.robot.est_pose.x, self.robot.est_pose.y)]
        self._update_hud(refresh_minimap=True)

    def handle_input(self, key: str) -> None:
        if key == "escape":
            application_quit()
        elif key == "space":
            self.paused = not self.paused
            if self.paused and self._minimap_ticks:
                self._update_hud(refresh_minimap=True)
        elif key == "enter" and self.paused:
            self.step_once = True
        elif key == "c":
            self.cam_idx = (self.cam_idx + 1) % len(self.CAMERA_MODES)
        elif key == "l":
            self.show_rays = not self.show_rays
        elif key == "f":
            self.robot.wall_correction = not self.robot.wall_correction
            self.reset_episode()
        elif key == "m":
            self.auto_mode = not self.auto_mode
            if self.auto_mode:
                if self.robot.status == "GOAL_REACHED":
                    self.robot.status = "NAVIGATING"
                self.robot.plan_path(reason="Resumed Auto A*")
            self._update_hud(refresh_minimap=True)
        elif key == "r":
            self.reset_episode()
        elif key == "n":
            self.reset_episode(new_seed=random.randint(1, 9999))
        elif key in ("+", "=", "plus"):
            self.noise_alpha = min(config.ENCODER_NOISE_MAX, round(self.noise_alpha + config.ENCODER_NOISE_STEP, 2))
            if self.noise_alpha > 0.0:
                self.saved_noise = self.noise_alpha
        elif key in ("-", "minus"):
            self.noise_alpha = max(0.0, round(self.noise_alpha - config.ENCODER_NOISE_STEP, 2))
            if self.noise_alpha > 0.0:
                self.saved_noise = self.noise_alpha
        elif key == "0":
            if self.noise_alpha > 0.0:
                self.saved_noise = self.noise_alpha
                self.noise_alpha = 0.0
            else:
                self.noise_alpha = self.saved_noise
        elif key == "scroll up":
            self.orbit_dist = max(4.5, self.orbit_dist - 0.9)
        elif key == "scroll down":
            self.orbit_dist = min(26.0, self.orbit_dist + 0.9)

    def _read_manual_keys(self) -> tuple[float, float] | None:
        v = 0.0
        omega = 0.0
        active = False
        if held_keys["w"] or held_keys["up arrow"]:
            v += config.MANUAL_V
            active = True
        if held_keys["s"] or held_keys["down arrow"]:
            v -= config.MANUAL_V
            active = True
        if held_keys["a"] or held_keys["left arrow"]:
            omega += config.MANUAL_OMEGA
            active = True
        if held_keys["d"] or held_keys["right arrow"]:
            omega -= config.MANUAL_OMEGA
            active = True
        return (v, omega) if active else None

    def _step_one_tick(self) -> None:
        manual = self._read_manual_keys()
        if manual is not None:
            self.auto_mode = False
        self.true_pose, self.last_v_l, self.last_v_r, self.collided, _ = advance(
            self.world, self.robot, self.true_pose, self.noise_alpha, self.auto_mode, manual
        )
        self.rays = self.robot.last_rays
        est = self.robot.est_pose
        self.peak_drift = max(self.peak_drift, math.hypot(est.x - self.true_pose.x, est.y - self.true_pose.y))
        self._minimap_ticks += 1

        # Record floor trails
        if abs(self.true_pose.x - self.true_trail[-1][0]) + abs(self.true_pose.y - self.true_trail[-1][1]) > 0.04:
            self.true_trail.append((self.true_pose.x, self.true_pose.y))
            if len(self.true_trail) > 1500:
                self.true_trail.pop(0)
        if abs(self.robot.est_pose.x - self.est_trail[-1][0]) + abs(self.robot.est_pose.y - self.est_trail[-1][1]) > 0.04:
            self.est_trail.append((self.robot.est_pose.x, self.robot.est_pose.y))
            if len(self.est_trail) > 1500:
                self.est_trail.pop(0)

    def frame_update(self) -> None:
        dt_real = min(time.dt, 0.08)
        self.anim_time += dt_real

        # Frame rate and simulation rate can differ. Count actual physics ticks,
        # but upload at most one texture per frame, including a multi-tick frame.
        before = (self.auto_mode, self.robot.status, self.robot.replan_count)
        single_step = self.step_once
        if self.step_once:
            self.step_once = False
            self._step_one_tick()
        elif not self.paused:
            self.sim_accum += dt_real
            # Avoid dropping a tick when 0.08 - 3 * 0.02 rounds below 0.02.
            ticks = int((self.sim_accum + 1e-12) / config.DT)
            self.sim_accum = max(0.0, self.sim_accum - ticks * config.DT)
            for _ in range(ticks):
                self._step_one_tick()

        self._update_3d_overlays()
        self._update_camera(dt_real)

        changed = before != (self.auto_mode, self.robot.status, self.robot.replan_count)
        self._update_hud(refresh_minimap=single_step or changed or self._minimap_ticks >= self.MINIMAP_INTERVAL)


def application_quit() -> None:
    from ursina import application

    application.quit()


_SIM_INSTANCE: DeliveryRobot3DApp | None = None


def update() -> None:
    """Ursina per-frame callback."""
    if _SIM_INSTANCE is not None:
        _SIM_INSTANCE.frame_update()


def input(key: str) -> None:  # noqa: A001 — Ursina requires module-level `input(key)`
    """Ursina keyboard/mouse event callback."""
    if _SIM_INSTANCE is not None:
        _SIM_INSTANCE.handle_input(key)


def main() -> None:
    global _SIM_INSTANCE
    args = parse_args()
    app = Ursina(size=(1280, 740), development_mode=False)
    window.update_aspect_ratio()
    _SIM_INSTANCE = DeliveryRobot3DApp(seed=args.seed, noise_alpha=args.noise, wall_correction=not args.odometry_only)
    app.run()


if __name__ == "__main__":
    main()
