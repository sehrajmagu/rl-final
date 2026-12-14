"""Constants fixed by docs/shared-spec.md. Change them only together with the spec."""

# §2 Sizes, §3 path-length bins
SIZES = (7, 11, 15)
PATH_BINS = ("short", "medium", "long")
MAX_SIZE = max(SIZES)
START = (1, 1)  # §1: the agent always starts in the top-left cell

# §4 Arms: arm = 3 * size_idx + path_idx
N_ARMS = len(SIZES) * len(PATH_BINS)  # 9
HARD_ARMS = (6, 7, 8)  # §11: the 15x15 arms, used for the headline metric

# §5 Observation and action
OBS_SHAPE = (3, MAX_SIZE, MAX_SIZE)  # channels: wall, agent, goal
WALL_CH, AGENT_CH, GOAL_CH = 0, 1, 2
N_ACTIONS = 4
UP, DOWN, LEFT, RIGHT = 0, 1, 2, 3
ACTION_DELTAS = {UP: (-1, 0), DOWN: (1, 0), LEFT: (0, -1), RIGHT: (0, 1)}  # (row, col)

# §7 When the teacher acts, §12 budget
NUM_ENVS = 8
NUM_STEPS = 128
STEPS_PER_UPDATE = NUM_ENVS * NUM_STEPS  # 1024
TOTAL_STEPS = 2_000_000
SEEDS = (0, 1, 2)

# §8 Context
EMA_ALPHA = 0.1

# §11 Evaluation
EVAL_EVERY = 100
EVAL_MAZES_PER_ARM = 300
EVAL_SEED_OFFSET = 1_000_000  # training maze seeds must stay below this


def t_max(n: int) -> int:
    """§6: episode step limit, 4N^2 (196, 484, 900)."""
    return 4 * n * n


def arm_to_size_path(arm: int) -> tuple[int, int]:
    """§4: arm -> (size_idx, path_idx). Arm 0 is 7x7 short, arm 8 is 15x15 long."""
    if not 0 <= arm < N_ARMS:
        raise ValueError(f"arm must be in [0, {N_ARMS}), got {arm}")
    return divmod(int(arm), len(PATH_BINS))


def size_path_to_arm(size_idx: int, path_idx: int) -> int:
    """§4: (size_idx, path_idx) -> arm = 3 * size_idx + path_idx."""
    if not 0 <= size_idx < len(SIZES) or not 0 <= path_idx < len(PATH_BINS):
        raise ValueError(f"bad (size_idx, path_idx) = ({size_idx}, {path_idx})")
    return len(PATH_BINS) * size_idx + path_idx
