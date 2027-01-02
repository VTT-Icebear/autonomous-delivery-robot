"""Complete Autonomous Delivery Robot Simulation (R1, R2, R3 & R4).

See simulation.py for the shared loop. The initial observation prepares
the first plan. Each movement ends with fresh sensors, map and plan so
both poses and the displayed rays refer to the same instant.

Controls:
- M                 : Toggle Autonomous A* mode / Manual mode
- Left-click        : Drive to custom point (switches to Manual target; press M to resume Auto)
- WASD / Arrows     : Manual wheel control
- + / - / 0         : Adjust encoder noise alpha or toggle ideal (0.00)
- L                 : Toggle laser rays visualization
- F                 : Switch between wall EKF and encoders, restart the same trial
- R                 : Reset robot, odometry, map & planner (same seed)
- N                 : Generate a new random seed and reset
- Space / Enter     : Pause-Resume / Single-step 1 tick while paused
- Esc               : Quit

Run with any seed chosen by the TA:
    python main.py --seed 42 --noise 0.01
"""

from __future__ import annotations

import argparse
import random

import pygame

import config
from renderer import Renderer
from robot import Robot
from simulation import advance
from world import TrueWorld


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Autonomous Delivery Robot — R1–R4 Capstone")
    parser.add_argument(
        "--seed",
        type=int,
        default=config.DEFAULT_SEED,
        help="Random seed for obstacle placement (default: 42)",
    )
    parser.add_argument(
        "--noise",
        type=float,
        default=config.ENCODER_NOISE_DEFAULT,
        help="Wheel encoder noise alpha (default: 0.01; 0 for ideal odometry)",
    )
    parser.add_argument("--odometry-only", action="store_true", help="Use wheel odometry without the wall EKF")
    return parser.parse_args()


def read_manual_keys(keys: pygame.key.ScancodeWrapper) -> tuple[float, float] | None:
    """Return desired (v, omega) if any WASD / Arrow key is pressed, else None."""
    v = 0.0
    omega = 0.0
    active = False

    if keys[pygame.K_w] or keys[pygame.K_UP]:
        v += config.MANUAL_V
        active = True
    if keys[pygame.K_s] or keys[pygame.K_DOWN]:
        v -= config.MANUAL_V
        active = True
    if keys[pygame.K_a] or keys[pygame.K_LEFT]:
        omega += config.MANUAL_OMEGA
        active = True
    if keys[pygame.K_d] or keys[pygame.K_RIGHT]:
        omega -= config.MANUAL_OMEGA
        active = True

    return (v, omega) if active else None


def main() -> None:
    args = parse_args()
    seed = args.seed
    noise_alpha = max(0.0, min(config.ENCODER_NOISE_MAX, args.noise))
    saved_noise = noise_alpha if noise_alpha > 0.0 else config.ENCODER_NOISE_DEFAULT

    world = TrueWorld(seed=seed)
    true_pose = world.get_start_pose()

    # STRICT SEPARATION: Robot gets ONLY start_pose, goal_cell, and known walls!
    robot = Robot(
        start_pose=true_pose,
        goal_cell=world.goal_cell,
        known_walls=world.get_known_walls(),
        wall_correction=not args.odometry_only,
    )
    renderer = Renderer()
    clock = pygame.time.Clock()

    auto_mode = True
    show_rays = True
    target_xy: tuple[float, float] | None = None
    true_trail: list[tuple[float, float]] = [(true_pose.x, true_pose.y)]
    est_trail: list[tuple[float, float]] = [(robot.est_pose.x, robot.est_pose.y)]
    last_v_l, last_v_r = 0.0, 0.0
    rays = world.cast_rays(true_pose)
    collided = False
    paused = False
    step_once = False
    running = True

    def reset_episode(new_seed: int | None = None) -> None:
        nonlocal seed, world, true_pose, rays, target_xy, true_trail, est_trail
        nonlocal last_v_l, last_v_r, collided, auto_mode, step_once
        step_once = False
        if new_seed is not None:
            seed = new_seed
            world = TrueWorld(seed=seed)
        else:
            world.reset_encoder_rng()
        true_pose = world.get_start_pose()
        renderer.peak_drift = 0.0
        robot.reset(
            start_pose=true_pose,
            goal_cell=world.goal_cell,
            known_walls=world.get_known_walls(),
        )
        rays = world.cast_rays(true_pose)
        target_xy = None
        auto_mode = True
        true_trail = [(true_pose.x, true_pose.y)]
        est_trail = [(robot.est_pose.x, robot.est_pose.y)]
        last_v_l, last_v_r = 0.0, 0.0
        collided = False

    while running:
        # Handle window, keyboard, and mouse events
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_RETURN and paused:
                    step_once = True
                elif event.key == pygame.K_l:
                    show_rays = not show_rays
                elif event.key == pygame.K_f:
                    robot.wall_correction = not robot.wall_correction
                    reset_episode()
                elif event.key == pygame.K_m:
                    auto_mode = not auto_mode
                    if auto_mode:
                        target_xy = None
                        if robot.status == "GOAL_REACHED":
                            robot.status = "NAVIGATING"
                        robot.plan_path(reason="Resumed Auto A*")
                elif event.key == pygame.K_r:
                    reset_episode()
                elif event.key == pygame.K_n:
                    reset_episode(new_seed=random.randint(1, 9999))
                elif event.key in (pygame.K_EQUALS, pygame.K_PLUS, pygame.K_KP_PLUS):
                    noise_alpha = min(config.ENCODER_NOISE_MAX, round(noise_alpha + config.ENCODER_NOISE_STEP, 2))
                    if noise_alpha > 0.0:
                        saved_noise = noise_alpha
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    noise_alpha = max(0.0, round(noise_alpha - config.ENCODER_NOISE_STEP, 2))
                    if noise_alpha > 0.0:
                        saved_noise = noise_alpha
                elif event.key in (pygame.K_0, pygame.K_KP0):
                    if noise_alpha > 0.0:
                        saved_noise = noise_alpha
                        noise_alpha = 0.0
                    else:
                        noise_alpha = saved_noise
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                clicked = renderer.screen_to_world(*event.pos)
                if clicked is not None:
                    target_xy = clicked
                    auto_mode = False

        if (not paused) or step_once:
            step_once = False
            manual = read_manual_keys(pygame.key.get_pressed())
            if manual is not None:
                auto_mode = False
                target_xy = None

            true_pose, last_v_l, last_v_r, collided, reached_custom = advance(
                world, robot, true_pose, noise_alpha, auto_mode, manual, target_xy
            )
            rays = robot.last_rays
            if reached_custom:
                target_xy = None

            # Record trails for visualization
            if abs(true_pose.x - true_trail[-1][0]) + abs(true_pose.y - true_trail[-1][1]) > 0.03:
                true_trail.append((true_pose.x, true_pose.y))
                if len(true_trail) > 2000:
                    true_trail.pop(0)
            if abs(robot.est_pose.x - est_trail[-1][0]) + abs(robot.est_pose.y - est_trail[-1][1]) > 0.03:
                est_trail.append((robot.est_pose.x, robot.est_pose.y))
                if len(est_trail) > 2000:
                    est_trail.pop(0)

        # --- STAGE 5: RENDER ---
        renderer.draw(
            world=world,
            robot=robot,
            true_pose=true_pose,
            rays=rays,
            v_l=last_v_l,
            v_r=last_v_r,
            noise_alpha=noise_alpha,
            auto_mode=auto_mode,
            show_rays=show_rays,
            collided=collided,
            paused=paused,
            target_xy=target_xy,
            true_trail=true_trail,
            est_trail=est_trail,
        )
        clock.tick(config.FPS)

    renderer.close()


if __name__ == "__main__":
    main()
