"""PinkLAB rotary pendulum kit, swing-up: start hanging, swing the pendulum up and hold it (sim-to-real pages).

This is the simulation we can change. The "real" kit is rl_shortcut/real_pendulum (a stand-in that cannot be opened).
It differs from pendulum_env.py (balance, pages 4-5) where the real kit differs:
  action    a in [-1, 1] -> arm angular acceleration 150 a rad/s^2 (a stepper motor follows a speed, not a torque);
            integrated to a speed command, clipped at +-5 rad/s
  arm rail  beyond +-125 deg the command is replaced by full braking
  pendulum  the solid pendulum without the coin (6.94 g); viscous + Coulomb friction at its bearing
  rates     physics 700 Hz, policy 58.33 Hz (every 12 physics steps)
A direct env (DirectRLEnv): the delay buffer and the sensor model need state between steps, which is simpler
to write as one class than as manager terms.

The gap to the real kit (class Gap): command delay, arm acceleration gain, friction scales, sensor model.
Every value is a (low, high) range; each pendulum draws its own value at every reset.
"""
import math

import isaaclab.sim as sim_utils
import torch
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import Articulation, ArticulationCfg
from isaaclab.envs import DirectRLEnv, DirectRLEnvCfg, ViewerCfg
from isaaclab.scene import InteractiveSceneCfg
from isaaclab.sim import SimulationCfg
from isaaclab.utils import configclass

from rl_shortcut import ROOT
from rl_shortcut.ppo import make_ppo_cfg

EXPERIMENT = "swingup"
SEED = 1                              # train.py default for this task: same PC, same command -> same numbers
PENDULUM_USD = str(ROOT / "assets/pinklab_pendulum/usd_nodisc/model_v3_nodisc.usd")

MAX_ACCEL = 150.0                     # arm angular acceleration of action 1 [rad/s^2]
MAX_ARM_SPEED = 5.0                   # arm speed limit [rad/s]
ARM_RAIL = math.radians(125.0)        # arm angle limit [rad]
PENDULUM_INERTIA = 3.258e-05          # about the pivot [kg m^2]
GRAVITY_TORQUE = 0.00694 * 9.81 * 0.05585     # m g d [N m]
VISCOUS = 0.60 * PENDULUM_INERTIA     # friction proportional to speed [N m s]
COULOMB = 2.50 * PENDULUM_INERTIA     # friction that only follows the direction [N m]
ENCODER_STEP = 2.0 * math.pi / 4096   # pendulum angle sensor: 12 bit [rad]
ENCODER_NOISE = 0.004                 # pendulum angle sensor noise [rad]
MOTOR_STEP = 2.0 * math.pi / 1600     # one step of the stepper motor [rad]
MAX_DELAY_STEPS = 48                  # commands kept in the buffer (48 / 700 = 69 ms)

ROBOT_CFG = ArticulationCfg(
    prim_path="/World/envs/env_.*/Robot",
    spawn=sim_utils.UsdFileCfg(usd_path=PENDULUM_USD),
    init_state=ArticulationCfg.InitialStateCfg(joint_pos={"base_to_arm": 0.0, "arm_to_pendulum": 0.0}),
    actuators={
        # arm: a drive that follows the given speed (stepper motor); its force limit is the holding torque
        "motor": ImplicitActuatorCfg(joint_names_expr=["base_to_arm"], stiffness=0.0, damping=16414.0,
                                     effort_limit_sim=0.14, velocity_limit_sim=50.0),
        # pendulum: no motor; friction is applied as a torque in _apply_action
        "pendulum": ImplicitActuatorCfg(joint_names_expr=["arm_to_pendulum"], stiffness=0.0, damping=0.0),
    },
)


@configclass
class Gap:
    """What the real kit does differently. (low, high): one value per pendulum, drawn at every reset."""
    delay_ms = (0.0, 0.0)             # time until a command reaches the arm [ms]
    accel = (1.0, 1.0)                # arm acceleration gain; 1 = accelerates as commanded
    viscous = (1.0, 1.0)              # scale of the friction proportional to speed
    coulomb = (1.0, 1.0)              # scale of the friction that only follows the direction
    sensor = False                    # True: observations as the real sensors give them


@configclass
class SwingupEnvCfg(DirectRLEnvCfg):
    sim: SimulationCfg = SimulationCfg(dt=1.0 / 700.0, render_interval=12)
    decimation = 12                   # 700 / 12 = 58.33 Hz
    episode_length_s = 8.0
    action_space = 1
    observation_space = 6
    state_space = 0
    scene: InteractiveSceneCfg = InteractiveSceneCfg(num_envs=4096, env_spacing=0.5, replicate_physics=True)
    robot: ArticulationCfg = ROBOT_CFG
    viewer = ViewerCfg(eye=(1.5, 1.5, 0.9), lookat=(0.0, 0.0, 0.1))

    gap: Gap = Gap()
    start_hanging = False             # True: always start hanging down (play, evaluation)
    # reward weights
    energy_weight = 0.5               # how far the pendulum's energy is from "upright and still"
    arm_center_weight = 0.02          # arm away from the middle [1/rad^2]
    arm_speed_weight = 0.001          # arm speed
    action_rate_weight = 0.01         # change of the action


def upright_score(theta):
    """1 = upright, 0 = hanging (theta: angle from upright)."""
    return (1.0 + torch.cos(theta)) / 2.0


def energy(theta, speed):
    """Pendulum energy relative to upright and still: 0 there, -1 hanging and still."""
    kinetic = 0.5 * PENDULUM_INERTIA * speed ** 2
    potential = GRAVITY_TORQUE * (torch.cos(theta) - 1.0)
    return (kinetic + potential) / (2.0 * GRAVITY_TORQUE)


def delayed_command(history, rows, delay_steps):
    """history[:, k] = the command k physics steps ago; each pendulum gets the one delay_steps ago."""
    return history[rows, delay_steps]


def encoder(theta, step, noise):
    """What the pendulum angle sensor reads: rounded to its resolution, plus noise."""
    return torch.round(theta / step) * step + noise * torch.randn_like(theta)


class SwingupEnv(DirectRLEnv):
    cfg: SwingupEnvCfg

    def __init__(self, cfg: SwingupEnvCfg, render_mode: str | None = None, **kwargs):
        super().__init__(cfg, render_mode, **kwargs)
        self.arm = self.robot.find_joints("base_to_arm")[0][0]
        self.pendulum = self.robot.find_joints("arm_to_pendulum")[0][0]
        self.action = torch.zeros(self.num_envs, device=self.device)
        self.previous_action = torch.zeros_like(self.action)
        self.arm_speed_command = torch.zeros_like(self.action)
        self.arm_angle_command = torch.zeros_like(self.action)      # arm angle counted in motor steps
        self.accel_history = torch.zeros(self.num_envs, MAX_DELAY_STEPS, device=self.device)   # recent commands
        self.delay_steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.accel_gain = torch.ones(self.num_envs, device=self.device)
        self.viscous_scale = torch.ones(self.num_envs, device=self.device)
        self.coulomb_scale = torch.ones(self.num_envs, device=self.device)
        self.measured_angle = torch.zeros_like(self.action)         # pendulum angle the sensor read last time
        self.rows = torch.arange(self.num_envs, device=self.device)

    def _setup_scene(self):
        self.robot = Articulation(self.cfg.robot)
        self.scene.clone_environments(copy_from_source=False)
        self.scene.articulations["robot"] = self.robot
        ground = sim_utils.GroundPlaneCfg(color=(0.12, 0.12, 0.14))
        ground.func("/World/Ground", ground)
        light = sim_utils.DomeLightCfg(intensity=700.0)
        light.func("/World/Light", light)

    # ---- action ----
    def _pre_physics_step(self, actions):
        self.previous_action = self.action
        self.action = actions.squeeze(-1).clamp(-1.0, 1.0)

    def _apply_action(self):
        """Called at every physics step (1/700 s)."""
        self.accel_history = torch.roll(self.accel_history, 1, dims=1)          # push the commands back by one
        self.accel_history[:, 0] = self.action * MAX_ACCEL * self.accel_gain    # the newest command in front
        accel = delayed_command(self.accel_history, self.rows, self.delay_steps)
        arm_angle = self.robot.data.joint_pos[:, self.arm]
        accel = torch.where(arm_angle >= ARM_RAIL, torch.full_like(accel, -MAX_ACCEL), accel)     # past the rail: brake
        accel = torch.where(arm_angle <= -ARM_RAIL, torch.full_like(accel, MAX_ACCEL), accel)
        self.arm_speed_command = (self.arm_speed_command + accel * self.physics_dt).clamp(-MAX_ARM_SPEED, MAX_ARM_SPEED)
        self.arm_angle_command = self.arm_angle_command + self.arm_speed_command * self.physics_dt
        self.robot.set_joint_velocity_target(self.arm_speed_command.unsqueeze(-1), joint_ids=[self.arm])
        speed = self.robot.data.joint_vel[:, self.pendulum]
        friction = -self.viscous_scale * VISCOUS * speed - self.coulomb_scale * COULOMB * torch.tanh(speed / 0.05)
        self.robot.set_joint_effort_target(friction.unsqueeze(-1), joint_ids=[self.pendulum])

    # ---- observation ----
    def upright_angle(self):
        """Pendulum angle: 0 = upright, +-pi = hanging."""
        angle = self.robot.data.joint_pos[:, self.pendulum] - math.pi      # joint value 0 = hanging
        return torch.atan2(torch.sin(angle), torch.cos(angle))

    def _get_observations(self):
        theta = self.upright_angle()
        arm_angle = self.robot.data.joint_pos[:, self.arm]
        arm_speed = self.robot.data.joint_vel[:, self.arm]
        pendulum_speed = self.robot.data.joint_vel[:, self.pendulum]
        if self.cfg.gap.sensor:                              # as the real sensors give them
            theta = encoder(theta, ENCODER_STEP, ENCODER_NOISE)
            difference = theta - self.measured_angle         # no speed sensor: angle difference / time
            difference = torch.atan2(torch.sin(difference), torch.cos(difference))
            pendulum_speed = difference / self.step_dt
            self.measured_angle = theta
            arm_angle = torch.floor(self.arm_angle_command / MOTOR_STEP) * MOTOR_STEP   # the arm is not measured: steps sent
            arm_speed = self.arm_speed_command
        observation = torch.stack([
            arm_angle,                                       # arm angle [rad]
            torch.sin(theta), torch.cos(theta),              # pendulum angle (continuous over a full turn)
            arm_speed,                                       # arm speed [rad/s]
            pendulum_speed,                                  # pendulum speed [rad/s]
            self.action,                                     # last action
        ], dim=-1)
        return {"policy": observation}

    # ---- reward ----
    def _get_rewards(self):
        theta = self.upright_angle()
        speed = self.robot.data.joint_vel[:, self.pendulum]
        upright = upright_score(theta)
        energy_error = energy(theta, speed)
        arm_angle = self.robot.data.joint_pos[:, self.arm]
        arm_speed = self.robot.data.joint_vel[:, self.arm]
        self.extras["log"] = {"upright": upright.mean(), "energy_error": energy_error.abs().mean()}
        return (upright
                - self.cfg.energy_weight * energy_error.abs().clamp(max=2.0)
                - self.cfg.arm_center_weight * arm_angle ** 2
                - self.cfg.arm_speed_weight * arm_speed ** 2
                - self.cfg.action_rate_weight * (self.action - self.previous_action) ** 2)

    # ---- end of episode ----
    def _get_dones(self):
        time_out = self.episode_length_buf >= self.max_episode_length - 1
        return torch.zeros_like(time_out), time_out          # only time ends an episode; the brake guards the rail

    # ---- reset ----
    def _reset_idx(self, env_ids):
        if env_ids is None:
            env_ids = self.robot._ALL_INDICES
        super()._reset_idx(env_ids)
        count = len(env_ids)
        position = torch.zeros(count, 2, device=self.device)
        velocity = torch.zeros(count, 2, device=self.device)
        if self.cfg.start_hanging:
            position[:, self.pendulum] = torch.empty(count, device=self.device).uniform_(-0.05, 0.05)
        else:                                                # pendulum anywhere on the circle, arm within +-57 deg
            position[:, self.pendulum] = torch.empty(count, device=self.device).uniform_(-math.pi, math.pi)
            position[:, self.arm] = torch.empty(count, device=self.device).uniform_(-1.0, 1.0)
            velocity[:, self.pendulum] = torch.empty(count, device=self.device).uniform_(-1.0, 1.0)
        self.robot.write_joint_state_to_sim(position, velocity, env_ids=env_ids)
        self.action[env_ids] = 0.0
        self.previous_action[env_ids] = 0.0
        self.arm_speed_command[env_ids] = 0.0
        self.arm_angle_command[env_ids] = position[:, self.arm]
        self.accel_history[env_ids] = 0.0
        self.measured_angle[env_ids] = torch.atan2(torch.sin(position[:, self.pendulum] - math.pi),
                                                   torch.cos(position[:, self.pendulum] - math.pi))
        # the gap: a new value for each pendulum
        gap = self.cfg.gap
        low, high = gap.delay_ms
        delay = torch.empty(count, device=self.device).uniform_(low / 1000.0, high / 1000.0)
        self.delay_steps[env_ids] = (delay / self.physics_dt).round().long().clamp(0, MAX_DELAY_STEPS - 1)
        for name, (low, high) in (("accel_gain", gap.accel), ("viscous_scale", gap.viscous), ("coulomb_scale", gap.coulomb)):
            getattr(self, name)[env_ids] = torch.empty(count, device=self.device).uniform_(low, high)


def gap_from_args(args):
    gap = Gap()
    for name in ("delay_ms", "accel", "viscous", "coulomb"):
        value = getattr(args, name, None)
        if value:
            if len(value) > 2:
                raise SystemExit(f"--{name}: one value, or LOW HIGH")
            setattr(gap, name, (value[0], value[-1]))
    gap.sensor = bool(getattr(args, "sensor", False))
    return gap


def gap_text(gap):
    def span(pair, unit=""):
        return f"{pair[0]:g}{unit}" if pair[0] == pair[1] else f"{pair[0]:g}~{pair[1]:g}{unit}"
    return (f"delay {span(gap.delay_ms, ' ms')}, accel x{span(gap.accel)}, viscous x{span(gap.viscous)}, "
            f"coulomb x{span(gap.coulomb)}, sensor {'real-like' if gap.sensor else 'perfect'}")


def experiment(args):
    name = getattr(args, "name", None)
    return f"{EXPERIMENT}_{name}" if name else EXPERIMENT


def make_env_cfg(args):
    cfg = SwingupEnvCfg()
    cfg.gap = gap_from_args(args)
    return cfg


def make_env(cfg, render_mode=None):
    return SwingupEnv(cfg, render_mode=render_mode)


def make_runner_cfg(args):
    return make_ppo_cfg(experiment(args), max_iterations=600, hidden=(64, 64), critic_hidden=(128, 128),
                        steps_per_env=32, entropy_coef=0.004, gamma=0.995, save_interval=100)
