"""Command line options for the sim-to-real gap of the swing-up task (no Isaac imports: usable before the app starts)."""


def add_gap_args(p):
    for name, text in (("delay_ms", "command delay [ms]"), ("accel", "arm acceleration gain"),
                       ("viscous", "viscous friction scale"), ("coulomb", "Coulomb friction scale")):
        p.add_argument(f"--{name}", type=float, nargs="+", default=None, metavar="X",
                       help=f"swingup: {text}; one value, or LOW HIGH to draw one per pendulum")
    p.add_argument("--sensor", action="store_true", help="swingup: observations as the real sensors give them")
    p.add_argument("--name", default=None, help="swingup: experiment name swingup_<name> (logs/, checkpoints/)")
