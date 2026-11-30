import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

import sys

from app.detector import get_model


PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODEL_DIR = PROJECT_ROOT / "pre-trained-model"
Q_TABLE_PATH = MODEL_DIR / "q_table_B.npy"

GRID_SIZE = 4
CELL_OVERLAP = 0.25
TILE_SIZE = 256
TILE_OVERLAP = 0.25
DETECTION_CONF = 0.05
STOP_CONF = 0.70
TOP_K = 3
MAX_STEPS = 20
RANDOM_SEED = 0


@lru_cache(maxsize=1)
def load_agent_modules():
    """
    Loads Agent B and evaluation modules
    Input/Pre-Condition: Existing pre-trained model scripts
    Output/Post-Condition: Returns the imported modules
    """

    modules = []
    model_path = str(MODEL_DIR)

    added_path = model_path not in sys.path

    if added_path:
        sys.path.insert(0, model_path)

    try:
        for name in ("rl_tile_search", "evaluate"):
            path = MODEL_DIR / f"{name}.py"
            spec = importlib.util.spec_from_file_location(name, path)

            if spec is None or spec.loader is None:
                raise ImportError(f"Unable to load {path}")

            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            modules.append(module)
    finally:
        if added_path:
            sys.path.remove(model_path)

    return tuple(modules)


@lru_cache(maxsize=1)
def load_q_table():
    """
    Loads the trained 30k-episode Q-learning policy
    Input/Pre-Condition: q_table_B.npy exists and has the expected shape
    Output/Post-Condition: Returns Q-table as a NumPy array
    """

    if not Q_TABLE_PATH.is_file():
        raise FileNotFoundError(f"Couldn't find the trained Agent B Q-table: {Q_TABLE_PATH}")

    q_table = np.load(Q_TABLE_PATH, allow_pickle=False)

    if q_table.shape != (1296, 4):
        raise ValueError(f"Q-table shape not expected: {q_table.shape}")

    return q_table


def select_candidate(detections, stripe, width, height, q_table, agent, stop_mode="early", verify=False):
    """
    Returns the trained Q-learning policy without ground-truth labels
    Input/Pre-Condition: YOLO detections, stripe scores, image size, trained Q-table,
                         Agent B module, and stopping settings
    Output/Post-Condition: Returns a candidate and regions examined
    """

    rects = agent.cell_rects(width, height, GRID_SIZE, CELL_OVERLAP)

    # use the candidate verification logic from Agent B
    verify_options = {}

    if verify:
        verify_options = {
            "min_side": 8.0,
            "aspect_range": (0.5, 5.0)
        }

    # select the highest-confidence box where the center is in each cell
    best_boxes = [None] * (GRID_SIZE * GRID_SIZE)
    confidence = np.zeros(GRID_SIZE * GRID_SIZE)

    for cell, rect in enumerate(rects):
        candidate = agent.select_candidate(
            detections,
            rect,
            cell=cell,
            **verify_options
        )

        if candidate is not None:
            best_boxes[cell] = candidate
            confidence[cell] = candidate.conf

    # Use the shared stopping rules and search tracker.
    rule = agent.StoppingRule(
        mode=stop_mode,
        stop_conf=STOP_CONF,
        min_conf=0.25
    )

    tracker = agent.SearchTracker(rule, GRID_SIZE * GRID_SIZE)

    # Start at the cell with the highest stripe score.
    stripe = np.asarray(stripe, dtype=float)
    order = np.argsort(-stripe, kind="stable")

    high = np.zeros(GRID_SIZE * GRID_SIZE, dtype=bool)

    for cell in order[:TOP_K]:
        high[cell] = stripe[cell] > 0

    checked = np.zeros(GRID_SIZE * GRID_SIZE, dtype=bool)
    position = int(order[0])
    steps = 0

    rng = np.random.default_rng(RANDOM_SEED)

    while True:
        if not checked[position]:
            checked[position] = True

            # observe cell using shared stopping logic
            should_stop = tracker.observe(position, confidence[position])

            if should_stop or tracker.all_searched:
                break

        if steps >= MAX_STEPS:
            break

        # encode the current cell and neighboring hints
        row, col = divmod(position, GRID_SIZE)
        code = 0

        for i, (dr, dc) in enumerate(agent.MOVES):
            nr, nc = row + dr, col + dc

            if (0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE and not checked[nr * GRID_SIZE + nc]):
                hint = 1 if high[nr * GRID_SIZE + nc] else 0
            else:
                hint = 2

            code += hint * (3 ** i)

        state = position * 81 + code
        action = agent.greedy(q_table[state], rng)

        dr, dc = agent.MOVES[action]
        nr, nc = row + dr, col + dc
        steps += 1

        if 0 <= nr < GRID_SIZE and 0 <= nc < GRID_SIZE:
            position = nr * GRID_SIZE + nc

    search_result = tracker.result()

    # no candidate met stopping rule
    if search_result.cell < 0:
        return {
            "detection": None,
            "regions_examined": search_result.regions_checked
        }

    candidate = best_boxes[search_result.cell]
    x1, y1, x2, y2 = candidate.box

    return {
        "detection": {
            "x1": float(x1),
            "y1": float(y1),
            "x2": float(x2),
            "y2": float(y2),
            "confidence": float(candidate.conf)
        },
        "regions_examined": search_result.regions_checked
    }


def detect_waldo_rl(image):
    """
    Searches an uploaded image using the trained Agent B policy
    Input/Pre-Condition: Validated Flask FileStorage image
    Output/Post-Condition: Returns detections and grid cells examined
    """

    agent, evaluator = load_agent_modules()
    q_table = load_q_table()
    model = get_model(TILE_SIZE)

    image.stream.seek(0)

    with Image.open(image.stream) as source:
        picture = source.convert("RGB")

    width, height = picture.size

    # match YOLO config used to build rl_cache.json
    detections = evaluator.detect(model, picture, TILE_SIZE, TILE_OVERLAP, DETECTION_CONF)

    rects = agent.cell_rects(width, height, GRID_SIZE, CELL_OVERLAP)

    stripe = np.array(agent.stripe_scores(picture, rects), dtype=float)

    result = select_candidate(detections, stripe, width, height, q_table, agent, stop_mode="early", verify=False)

    # YOLO scans the whole image before RL policy runs
    stride = int(TILE_SIZE * (1- TILE_OVERLAP))
    tiles_processed = (len(evaluator.tile_starts(width, TILE_SIZE, stride)) * len(evaluator.tile_starts(height, TILE_SIZE, stride)))

    return {
        "detections": ([result["detection"]] if result["detection"] is not None else []),
        "regions_examined": result["regions_examined"],
        "yolo_tiles_processed": tiles_processed,
        "search_method": "q_learning_b"
    }
