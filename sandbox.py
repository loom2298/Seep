import json
import math
import os
import random
import time
import numpy as np
import pygame

W, H = 160, 120
SCALE = 5
FPS = 60

EMPTY, SAND, WATER, WALL = 0, 1, 2, 3
WET_SAND = 4  # only used for drawing
SPOUT, SEED, PLANT, DEAD = 5, 6, 7, 8
CLAY, WET_CLAY = 9, 10  # clay: soaks and passes water very slowly

PALETTE = np.array([
    (20, 22, 30),        # empty
    (230, 200, 110),     # sand
    (60, 120, 220),      # water
    (120, 120, 132),     # wall
    (150, 118, 66),      # wet sand: darker and browner
    (80, 110, 150),      # spout pipe
    (140, 95, 50),       # seed
    (70, 175, 70),       # plant
    (80, 62, 56),        # dead seed
    (178, 98, 72),       # clay
    (112, 62, 56),       # wet clay
], dtype=np.float32)

# How much each material's colour varies from cell to cell (0 = flat).
VARIATION = np.array([0.0, 0.22, 0.12, 0.18, 0.22, 0.08, 0.10, 0.25, 0.10, 0.14, 0.14], dtype=np.float32)

# --- Water-in-sand tuning --------------------------------------------------
POROSITY = 0.35   # share of a sand cell that is gaps; one wet cell "costs" this much water
ABSORB = 0.35     # chance per tick that dry sand next to water takes some in
DRAIN = 0.6       # chance per tick that water moves down through sand
SPREAD = 0.25     # chance per tick that water spreads sideways through sand
LEAK = 0.10       # chance per tick that wet sand seeps out into open air
# Clay is much tighter than sand, so water passes through it slowly.
CLAY_ABSORB = 0.07
CLAY_DRAIN = 0.03
CLAY_SPREAD = 0.015

# --- Seed tuning -----------------------------------------------------------
GROW_UP = 1 / 250      # moisture gained per tick per damp neighbouring cell
DRY_DOWN = 1 / 1500    # moisture lost per tick when the soil around it is dry
DROWN_UP = 1 / 150     # waterlogging gained per tick when the soil is saturated
FLOOD_UP = 1 / 70      # waterlogging gained per tick when standing water touches the seed
DROWN_DOWN = 1 / 400   # waterlogging lost per tick when it is no longer saturated
STEM_LEN = 6           # how tall a grown plant gets
STEM_EVERY = 10        # ticks between stem growth steps
RAN_DRY_TICKS = 600    # ticks after the tank empties before the level counts as lost
WIN_SCREEN_DELAY = 100  # ticks to watch the plant grow before the Level Completed screen
PANEL_H = 114           # height of the information panel above the game area

rng = np.random.default_rng()
NOISE = rng.random((H, W)).astype(np.float32)


# ---------------------------------------------------------------------------
# Physics
# ---------------------------------------------------------------------------
RATES = {SAND: (ABSORB, DRAIN, SPREAD), CLAY: (CLAY_ABSORB, CLAY_DRAIN, CLAY_SPREAD)}


def settle(g, wt, x, y, rand):
    """Water movement inside resting soil (sand or clay). wt[y][x] is True if it is wet."""
    row = g[y]
    absorb, drain, spread = RATES[row[x]]

    if wt[y][x]:
        # 1. Drain downward through the gaps between grains.
        below = g[y + 1][x]
        if (below == SAND or below == CLAY) and not wt[y + 1][x]:
            if rand() < min(drain, RATES[below][1]):
                wt[y + 1][x] = True
                wt[y][x] = False
            return

        a = -1 if rand() < 0.5 else 1

        # 2. Saturated below: spread sideways through dry soil.
        for dx in (a, -a):
            nx = x + dx
            if 0 <= nx < W and (row[nx] == SAND or row[nx] == CLAY) and not wt[y][nx]:
                if rand() < min(spread, RATES[row[nx]][2]):
                    wt[y][nx] = True
                    wt[y][x] = False
                return

        # 3. Edge of a sand pile: seep out into open air at the side (clay holds on to its water).
        if row[x] == SAND:
            for dx in (a, -a):
                nx = x + dx
                if 0 <= nx < W and row[nx] == EMPTY:
                    if rand() < LEAK:
                        wt[y][x] = False
                        if rand() < POROSITY:
                            row[nx] = WATER
                    return

    else:
        # Dry soil soaks up water from the sides and from above.
        for nx, ny in ((x, y - 1), (x - 1, y), (x + 1, y)):
            if 0 <= nx < W and 0 <= ny < H and g[ny][nx] == WATER:
                if rand() < absorb:
                    wt[y][x] = True
                    if rand() < POROSITY:
                        g[ny][nx] = EMPTY
                return


def step(grid, wet):
    # Plain Python lists are much faster to index than numpy arrays.
    g = grid.tolist()
    wt = wet.tolist()
    moved = [[False] * W for _ in range(H)]
    rand = random.random

    for y in range(H - 2, -1, -1):
        row = g[y]
        below_row = g[y + 1]
        xs = [x for x, v in enumerate(row) if v]
        random.shuffle(xs)

        for x in xs:
            if moved[y][x]:
                continue
            m = row[x]
            if m == CLAY:
                settle(g, wt, x, y, rand)
                continue
            if m == EMPTY or m == WALL or m >= SPOUT:
                continue  # empty space and solid things never move

            below = below_row[x]
            a = -1 if rand() < 0.5 else 1

            if m == SAND:
                if below == EMPTY or below == WATER:
                    row[x] = below
                    below_row[x] = SAND
                    wt[y + 1][x] = wt[y][x]
                    wt[y][x] = False
                    moved[y + 1][x] = True
                    continue
                for dx in (a, -a):
                    nx = x + dx
                    if 0 <= nx < W and (below_row[nx] == EMPTY or below_row[nx] == WATER):
                        row[x] = below_row[nx]
                        below_row[nx] = SAND
                        wt[y + 1][nx] = wt[y][x]
                        wt[y][x] = False
                        moved[y + 1][nx] = True
                        break
                else:
                    settle(g, wt, x, y, rand)

            elif m == WATER:
                if below == EMPTY:
                    row[x] = EMPTY
                    below_row[x] = WATER
                    moved[y + 1][x] = True
                    continue
                for dx in (a, -a):
                    nx = x + dx
                    if 0 <= nx < W and below_row[nx] == EMPTY:
                        row[x] = EMPTY
                        below_row[nx] = WATER
                        moved[y + 1][nx] = True
                        break
                else:
                    for dx in (a, -a):
                        nx = x + dx
                        if 0 <= nx < W and row[nx] == EMPTY:
                            row[x] = EMPTY
                            row[nx] = WATER
                            moved[y][nx] = True
                            break

    grid[:] = np.array(g, dtype=np.uint8)
    wet[:] = np.array(wt, dtype=bool)


# ---------------------------------------------------------------------------
# Drawing walls (the player's only tool)
# ---------------------------------------------------------------------------
def paint_wall(lv, cx, cy, r):
    """Draw wall cells in a circle, spending ink. Terrain and existing walls are left alone."""
    grid, fixed, mask, ink = lv["grid"], lv["fixed"], lv["ink_mask"], lv["ink"]
    log = lv["strokes"][-1] if lv["strokes"] else None
    reach = math.ceil(r)
    for y in range(cy - reach, cy + reach + 1):
        for x in range(cx - reach, cx + reach + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 > r * r:
                continue
            if not (0 <= x < W and 0 <= y < H) or fixed[y, x] or grid[y, x] == WALL:
                continue
            if ink[0] <= 0:
                return
            grid[y, x] = WALL
            mask[y, x] = True
            ink[0] -= 1
            if log is not None:
                log.append((x, y))


def erase_wall(lv, cx, cy, r):
    """Remove walls the player drew (never the level's own rock) and refund the ink."""
    grid, mask, ink = lv["grid"], lv["ink_mask"], lv["ink"]
    reach = math.ceil(r)
    for y in range(cy - reach, cy + reach + 1):
        for x in range(cx - reach, cx + reach + 1):
            if (x - cx) ** 2 + (y - cy) ** 2 > r * r:
                continue
            if 0 <= x < W and 0 <= y < H and mask[y, x] and grid[y, x] == WALL:
                grid[y, x] = EMPTY
                mask[y, x] = False
                ink[0] += 1


def undo_stroke(lv):
    """Take back the last wall the player drew and refund its ink."""
    while lv["strokes"]:
        cells = lv["strokes"].pop()
        undone = False
        for x, y in cells:
            if lv["ink_mask"][y, x] and lv["grid"][y, x] == WALL:
                lv["grid"][y, x] = EMPTY
                lv["ink_mask"][y, x] = False
                lv["ink"][0] += 1
                undone = True
        if undone:
            return True
    return False


LAZY = 2.0   # cells the brush trails behind the mouse; this smooths out hand wobble


def lazy_follow(brush, target, lazy):
    """Move the brush towards the mouse, but only once the mouse is more than `lazy` cells away."""
    dx, dy = target[0] - brush[0], target[1] - brush[1]
    d = math.hypot(dx, dy)
    if d <= lazy:
        return brush
    k = (d - lazy) / d
    return (brush[0] + dx * k, brush[1] + dy * k)


def new_input_state():
    return {"prev": {0: None, 2: None}, "brush": {0: None, 2: None}, "anchor": None, "end": None}


def update_drawing(lv, st, buttons, mouse_f, cell, in_game, shift, radius):
    """Turn mouse input into walls: smooth freehand drawing, erasing, and Shift+drag straight lines."""
    playing = lv["status"] == "playing"
    left = bool(buttons[0]) and playing

    # Straight-line mode (Shift held when the stroke began): a preview follows the mouse,
    # and the wall is drawn when the button is released.
    if st["anchor"] is not None:
        if left:
            if in_game:
                st["end"] = cell
        else:
            if playing:
                lv["strokes"].append([])
                stroke(lv, st["anchor"], st["end"], radius)
            st["anchor"] = None
        st["prev"][0] = None
    elif left and in_game and st["prev"][0] is None and shift:
        st["anchor"] = st["end"] = cell

    for btn, erasing in ((0, False), (2, True)):
        if btn == 0 and st["anchor"] is not None:
            continue
        if buttons[btn] and playing and in_game:
            if st["prev"][btn] is None:                 # a new stroke begins
                st["brush"][btn] = mouse_f
                if btn == 0:
                    lv["strokes"].append([])            # so Ctrl+Z can undo it
                start = cell
            else:
                st["brush"][btn] = lazy_follow(st["brush"][btn], mouse_f, 0.0 if erasing else LAZY)
                start = st["prev"][btn]
            bx, by = st["brush"][btn]
            target = (int(bx), int(by))
            stroke(lv, start, target, radius, erase=erasing)
            st["prev"][btn] = target
        else:
            st["prev"][btn] = None


def stroke(lv, p0, p1, r, erase=False):
    """Draw or erase along the line from p0 to p1 so fast mouse moves leave no gaps."""
    x0, y0 = p0
    x1, y1 = p1
    n = max(1, abs(x1 - x0), abs(y1 - y0))
    for i in range(n + 1):
        t = i / n
        cx, cy = round(x0 + (x1 - x0) * t), round(y0 + (y1 - y0) * t)
        if erase:
            erase_wall(lv, cx, cy, r)
        else:
            paint_wall(lv, cx, cy, r)


# ---------------------------------------------------------------------------
# Saved progress: the best star rating for each level
# ---------------------------------------------------------------------------
def load_progress(path):
    try:
        with open(path) as f:
            data = json.load(f)
        return [max(0, min(3, int(v))) for v in data][:5] + [0] * (5 - len(data))
    except Exception:
        return [0] * 5


def save_progress(path, stars):
    try:
        with open(path, "w") as f:
            json.dump(stars, f)
    except Exception:
        pass            # a read-only folder must never crash the game


# ---------------------------------------------------------------------------
# Levels
# ---------------------------------------------------------------------------
def blank_level(title, hint, ink, par, fact="", final=False, tip=""):
    grid = np.zeros((H, W), dtype=np.uint8)
    fixed = np.zeros((H, W), dtype=bool)
    grid[H - 3:, :] = WALL
    fixed[H - 3:, :] = True
    return {
        "grid": grid, "fixed": fixed, "wet": np.zeros((H, W), dtype=bool),
        "ink_mask": np.zeros((H, W), dtype=bool),
        "seeds": [], "spouts": [], "ink": [ink], "ink_max": ink, "par": par,
        "title": title, "hint": hint, "fact": fact, "final": final, "tip": tip, "strokes": [],
        "status": "playing", "message": "", "dry_ticks": 0, "won_ticks": 0, "stars": 0,
        "released": False,
    }


def add_rock(lv, x0, x1, y0, y1):
    lv["grid"][y0:y1 + 1, x0:x1 + 1] = WALL
    lv["fixed"][y0:y1 + 1, x0:x1 + 1] = True


def add_spout(lv, x, y, tank, rate=0.6):
    lv["grid"][y, x - 1:x + 2] = SPOUT
    lv["fixed"][y, x - 1:x + 2] = True
    lv["spouts"].append({"x": x, "y": y, "tank": tank, "rate": rate})


def add_seed(lv, x, y, grow=GROW_UP):
    lv["grid"][y, x] = SEED
    lv["fixed"][y, x] = True
    lv["seeds"].append({"x": x, "y": y, "moist": 0.0, "drown": 0.0, "grow": grow,
                        "state": "alive", "stem": 0, "timer": 0, "mood": "Thirsty"})


def level_one():
    lv = blank_level("Level 1: Water the seed",
                     "Draw a ramp so the water reaches the seed. Short walls save ink.",
                     ink=LEVEL_INK[1], par=LEVEL_PAR[1],
                     fact="Soil holds water in tiny gaps between its grains. Too little and plants "
                          "wilt, too much and the roots run out of air.",
                     tip="Start a ramp at the end of the table and slope it down into the basin "
                         "so the water slides onto the sand.")
    add_rock(lv, 30, 66, 52, 54)            # the table the water lands on
    add_spout(lv, 48, 20, tank=80)          # the tank above it
    add_rock(lv, 95, 125, 90, H - 4)        # pillar holding the basin
    add_rock(lv, 95, 95, 80, 89)            # basin walls
    add_rock(lv, 125, 125, 80, 89)
    lv["grid"][82:90, 96:125] = SAND        # sand bed inside the basin
    add_seed(lv, 110, 86)                   # seed buried in the sand
    return lv


def level_two():
    lv = blank_level("Level 2: Build a dam",
                     "The water spills away. Build a dam so it soaks through the sand.",
                     ink=LEVEL_INK[2], par=LEVEL_PAR[2],
                     fact="Slow sand filters clean drinking water by letting it seep gently "
                          "through a deep bed of sand.",
                     tip="Build a wall at the far left end of the cliff so the water pools behind it "
                         "and soaks through the sand filter, instead of rushing past.")
    add_rock(lv, 14, 62, 67, H - 4)         # cliff the water runs along
    add_rock(lv, 62, 72, 48, 62)            # aqueduct roof ...
    add_rock(lv, 62, 72, 67, 69)            # ... and floor
    lv["grid"][63:67, 62:73] = SAND         # the sand filter plugging the tunnel
    add_rock(lv, 66, 110, 100, H - 4)       # pillar holding the basin
    add_rock(lv, 66, 66, 88, 99)
    add_rock(lv, 110, 110, 88, 99)
    lv["grid"][92:100, 67:110] = SAND       # sand bed
    add_spout(lv, SPOUT_X_L2, 20, tank=200)
    add_seed(lv, 74, 97, grow=1 / 450)      # a delicate seed: slow to grow
    return lv


def level_three():
    lv = blank_level("Level 3: Two thirsty seeds",
                     "Guide the water to both seeds. Mind your ink!",
                     ink=LEVEL_INK[3], par=LEVEL_PAR[3],
                     fact="Irrigation systems share limited water between many crops by "
                          "controlling how fast it flows to each one.",
                     tip="Draw one ramp on each side of the peak, each sloping down into a basin.")
    for i in range(12):                     # a stepped peak that splits the water
        add_rock(lv, 80 - i, 80 + i, 40 + i, 40 + i)
    add_rock(lv, 20, 56, 80, H - 4)         # left basin
    add_rock(lv, 20, 20, 68, 79)
    add_rock(lv, 56, 56, 68, 79)
    lv["grid"][70:80, 21:56] = SAND
    add_rock(lv, 104, 140, 80, H - 4)       # right basin
    add_rock(lv, 104, 104, 68, 79)
    add_rock(lv, 140, 140, 68, 79)
    lv["grid"][70:80, 105:140] = SAND
    add_spout(lv, 80, 14, tank=TANK_L3)
    add_seed(lv, 38, 76)
    add_seed(lv, 122, 76)
    return lv


def split_peak(lv):
    """A stepped rock peak under the spout that splits the falling water left and right."""
    for i in range(12):
        add_rock(lv, 80 - i, 80 + i, 40 + i, 40 + i)


def add_basin(lv, x0, x1, clay_rows=0):
    """A walled basin on a rock pillar: sand on the bottom, with an optional clay cap on top."""
    add_rock(lv, x0, x1, 80, H - 4)
    add_rock(lv, x0, x0, 68, 79)
    add_rock(lv, x1, x1, 68, 79)
    lv["grid"][74:80, x0 + 1:x1] = SAND
    lv["grid"][70:74, x0 + 1:x1] = SAND if clay_rows == 0 else CLAY


def level_four():
    lv = blank_level("Level 4: Slow clay",
                     "Water is scarce and clay is slow. Don't let a drop escape.",
                     ink=LEVEL_INK[4], par=LEVEL_PAR[4],
                     fact="Clay grains are so tiny that water squeezes through very slowly. "
                          "That is why clay soil holds puddles.",
                     tip="Draw a ramp down the right side of the peak, then a small wall on the left "
                         "of the peak so no water escapes that way. Then be patient: clay is slow.")
    split_peak(lv)
    add_basin(lv, 104, 140, clay_rows=4)
    add_spout(lv, 80, 14, tank=TANK_L4)
    add_seed(lv, 122, 77, grow=1 / 450)     # buried in the sand under the clay
    return lv


def level_five():
    lv = blank_level("Level 5: Sand and clay",
                     "Sand drinks fast and clay drinks slowly. Feed both seeds.",
                     ink=LEVEL_INK[5], par=LEVEL_PAR[5],
                     fact="Farmers water sandy soil little and often, and clay soil slowly, "
                          "because the two soils hold water very differently.",
                     final=True,
                     tip="One thin ramp down to each basin. The clay side is slow, so keep watching. "
                         "Hold M to see the water move.")
    split_peak(lv)
    add_basin(lv, 20, 56)                   # left basin: all sand, drinks quickly
    add_basin(lv, 104, 140, clay_rows=4)    # right basin: sand under a clay cap
    add_spout(lv, 80, 14, tank=TANK_L5)
    add_seed(lv, 38, 77, grow=1 / 450)
    add_seed(lv, 122, 77, grow=1 / 450)
    return lv


# Per-level settings that were tuned by simulation.
LEVEL_INK = {1: 260, 2: 120, 3: 270, 4: 150, 5: 200}   # how much ink the player starts with
LEVEL_PAR = {1: 130, 2: 45, 3: 140, 4: 90, 5: 140}     # ink a good solution uses (3 stars up to 1.25x this)
SPOUT_X_L2 = 20
TANK_L3 = 90
TANK_L4 = 22
TANK_L5 = 58

LEVELS = [level_one, level_two, level_three, level_four, level_five]


# ---------------------------------------------------------------------------
# Level rules: spouts, seeds, win and lose
# ---------------------------------------------------------------------------
def update_seed(lv, sd):
    grid, wet, fixed = lv["grid"], lv["wet"], lv["fixed"]
    x, y = sd["x"], sd["y"]

    if sd["state"] == "dead":
        return

    if sd["state"] == "grown":
        sd["timer"] += 1
        if sd["stem"] < STEM_LEN and sd["timer"] % STEM_EVERY == 0:
            ty = y - sd["stem"] - 1
            if ty >= 0 and grid[ty, x] in (EMPTY, SAND) and not fixed[ty, x]:
                grid[ty, x] = PLANT
                fixed[ty, x] = True
                sd["stem"] += 1
            else:
                sd["stem"] = STEM_LEN   # blocked: stop growing
        return

    # Look at the 8 cells around the seed.
    y0, y1 = max(0, y - 1), min(H, y + 2)
    x0, x1 = max(0, x - 1), min(W, x + 2)
    patch = grid[y0:y1, x0:x1]
    wet_cells = int(((patch == SAND) & wet[y0:y1, x0:x1]).sum())
    water_cells = int((patch == WATER).sum())

    if water_cells >= 1 or wet_cells >= 7:
        sd["mood"] = "Too wet!"
    elif wet_cells >= 1:
        sd["mood"] = "Growing"
    else:
        sd["mood"] = "Thirsty"

    # Roots suffocate quickly in standing water, more slowly in saturated soil.
    if water_cells >= 1:
        sd["drown"] += FLOOD_UP
    elif wet_cells >= 7:
        sd["drown"] += DROWN_UP
    else:
        sd["drown"] = max(0.0, sd["drown"] - DROWN_DOWN)

    # Only damp (not soaked, not flooded) soil makes it grow.
    if 1 <= wet_cells <= 6 and water_cells == 0:
        sd["moist"] += sd["grow"] * min(wet_cells, 3)
    elif water_cells == 0:
        sd["moist"] = max(0.0, sd["moist"] - DRY_DOWN)

    if sd["drown"] >= 1.0:
        sd["state"] = "dead"
        grid[y, x] = DEAD
    elif sd["moist"] >= 1.0:
        sd["state"] = "grown"
        grid[y, x] = PLANT


def emit_water(lv):
    if not lv["released"]:
        return                      # still planning: the tank stays shut until SPACE is pressed
    grid = lv["grid"]
    for sp in lv["spouts"]:
        if sp["tank"] > 0 and grid[sp["y"] + 1, sp["x"]] == EMPTY and random.random() < sp["rate"]:
            grid[sp["y"] + 1, sp["x"]] = WATER
            sp["tank"] -= 1


def star_rating(lv):
    used = lv["ink_max"] - lv["ink"][0]
    if used <= lv["par"] * 1.25:
        return 3
    if used <= lv["par"] * 1.6:
        return 2
    return 1


def update_level(lv):
    for sd in lv["seeds"]:
        update_seed(lv, sd)
    if not lv["seeds"] or lv["status"] != "playing":
        return

    if any(s["state"] == "dead" for s in lv["seeds"]):
        lv["status"] = "lost"
        lv["message"] = "The roots were waterlogged. Press R to try again."
    elif all(s["state"] == "grown" for s in lv["seeds"]):
        lv["status"] = "won"
        lv["stars"] = star_rating(lv)
    else:
        # Out of water: once the tank is empty and the seeds stop changing, it is over.
        tank_empty = all(sp["tank"] <= 0 for sp in lv["spouts"])
        progress = sum(s["moist"] + s["drown"] for s in lv["seeds"])
        if tank_empty and abs(progress - lv.get("last_progress", -1.0)) < 1e-9:
            lv["dry_ticks"] += 1
            if lv["dry_ticks"] >= RAN_DRY_TICKS:
                lv["status"] = "lost"
                lv["message"] = "The water ran out. Press R to try again."
        else:
            lv["dry_ticks"] = 0
        lv["last_progress"] = progress


# ---------------------------------------------------------------------------
# Drawing
# ---------------------------------------------------------------------------
def render(grid, wet, frame):
    """Turn the grid into an RGB image with per-cell colour variation."""
    idx = grid.copy()
    idx[(grid == SAND) & wet] = WET_SAND
    idx[(grid == CLAY) & wet] = WET_CLAY
    shimmer = np.roll(NOISE, frame // 3, axis=1)
    noise = np.where(grid == WATER, shimmer, NOISE)
    var = VARIATION[idx]
    rgb = PALETTE[idx] * (1.0 + var * (noise - 0.5) * 2.0)[..., None]
    rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    return rgb.transpose(1, 0, 2)  # pygame wants (W, H, 3)


def make_font(size, bold=False):
    """A clean sans-serif font; falls back to pygame's default if none of these exist."""
    return pygame.font.SysFont("segoeui,arial,helvetica,dejavusans,liberationsans", size, bold=bold)


def render_moisture(grid, wet):
    """Moisture view: sand glows from dry brown to bright blue, and the rest fades back."""
    w = wet.astype(np.float32)

    def blur(a):
        return (a + np.roll(a, 1, 0) + np.roll(a, -1, 0) + np.roll(a, 1, 1) + np.roll(a, -1, 1)) / 5.0

    smooth = np.clip(blur(blur(w)) * 1.7, 0.0, 1.0)[..., None]
    rgb = PALETTE[grid] * 0.35
    dry, soaked = np.array((75, 62, 42), np.float32), np.array((40, 200, 255), np.float32)
    sand = (grid == SAND)[..., None]
    rgb = np.where((grid >= SEED)[..., None] & (grid != SPOUT)[..., None], PALETTE[grid], rgb)
    rgb = np.where(sand, dry + (soaked - dry) * smooth, rgb)
    rgb = np.where((grid == CLAY)[..., None], np.array((105, 52, 46), np.float32) + (soaked - np.array((105, 52, 46), np.float32)) * smooth, rgb)
    rgb = np.where((grid == WATER)[..., None], np.array((150, 215, 255), np.float32), rgb)
    return np.clip(rgb, 0, 255).astype(np.uint8).transpose(1, 0, 2)


def make_sounds():
    """Build small sound effects from maths, so no sound files are needed. {} if there is no audio."""
    try:
        pygame.mixer.init(22050, -16, 1)
        rate, _, chans = pygame.mixer.get_init()

        def to_sound(wave):
            arr = (np.clip(wave, -1.0, 1.0) * 32767 * 0.5).astype(np.int16)
            if chans > 1:
                arr = np.repeat(arr[:, None], chans, axis=1)
            return pygame.sndarray.make_sound(np.ascontiguousarray(arr))

        def notes(freqs, each, decay=6.0):
            parts = []
            for f in freqs:
                t = np.arange(int(rate * each)) / rate
                parts.append(np.sin(2 * np.pi * f * t) * np.exp(-decay * t))
            return np.concatenate(parts)

        n = int(rate * 0.8)
        t = np.arange(n) / rate
        noise = np.random.default_rng().standard_normal(n)
        gush = np.convolve(noise, np.ones(14) / 14, mode="same") * np.exp(-2.5 * t) * 2.5
        sweep = 2 * np.pi * np.cumsum(np.linspace(170, 60, n)) / rate
        thud = np.sin(sweep) * np.exp(-4.5 * t)
        sounds = {
            "release": to_sound(gush),
            "grow": to_sound(notes((523, 659, 784), 0.11)),
            "win": to_sound(notes((523, 659, 784, 1047), 0.16, decay=4.0)),
            "drown": to_sound(thud),
            "lose": to_sound(notes((330, 262), 0.28, decay=4.0)),
        }
        sounds["release"].set_volume(0.25)      # the gush is the loudest, so keep it quiet
        return sounds
    except Exception:
        return {}


def draw_text(screen, font, text, pos, colour=(255, 255, 255)):
    screen.blit(font.render(text, True, (0, 0, 0)), (pos[0] + 1, pos[1] + 1))
    screen.blit(font.render(text, True, colour), pos)


def draw_centered(screen, font, text, y, colour, shadow=True):
    surf = font.render(text, True, colour)
    dark = font.render(text, True, (0, 0, 0)) if shadow else None
    max_w = screen.get_width() - 24
    if surf.get_width() > max_w:                    # too wide for the window: shrink it to fit
        size = (max_w, max(1, int(surf.get_height() * max_w / surf.get_width())))
        surf = pygame.transform.smoothscale(surf, size)
        if dark is not None:
            dark = pygame.transform.smoothscale(dark, size)
    x = (screen.get_width() - surf.get_width()) // 2
    if dark is not None:
        screen.blit(dark, (x + 2, y + 2))
    screen.blit(surf, (x, y))


def wrap_text(font, text, max_w):
    """Split text into lines that each fit within max_w pixels."""
    lines, cur = [], ""
    for word in text.split():
        trial = (cur + " " + word).strip()
        if cur and font.size(trial)[0] > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    if cur:
        lines.append(cur)
    return lines


def draw_seed_meters(screen, lv, font):
    for sd in lv["seeds"]:
        sx, sy = sd["x"] * SCALE, sd["y"] * SCALE
        left = sx - 20
        top = sy - 18 - (sd["stem"] * SCALE if sd["state"] == "grown" else 0)
        if sd["state"] == "alive":
            colour = {"Thirsty": (230, 200, 110), "Growing": (120, 230, 120)}.get(sd["mood"], (255, 110, 110))
            draw_text(screen, font, sd["mood"], (left, top - 27), colour)
            pygame.draw.rect(screen, (30, 30, 40), (left - 1, top - 1, 42, 14))
            pygame.draw.rect(screen, (90, 190, 90), (left, top, int(40 * min(1.0, sd["moist"])), 5))
            pygame.draw.rect(screen, (220, 70, 70), (left, top + 7, int(40 * min(1.0, sd["drown"])), 5))


def star_points(cx, cy, r):
    pts = []
    for i in range(10):
        ang = -math.pi / 2 + i * math.pi / 5
        rad = r if i % 2 == 0 else r * 0.45
        pts.append((cx + rad * math.cos(ang), cy + rad * math.sin(ang)))
    return pts


def make_gradient(w, h, top, bottom):
    """A vertical colour gradient, used for the title and Level Completed backgrounds."""
    surf = pygame.Surface((w, h))
    for y in range(h):
        t = y / h
        colour = tuple(int(top[i] + (bottom[i] - top[i]) * t) for i in range(3))
        pygame.draw.line(surf, colour, (0, y), (w, y))
    return surf


def draw_hint(screen, font, text):
    """A translucent box at the bottom of the game area with the level's hint."""
    w = screen.get_width()
    lines = wrap_text(font, text, w - 80)
    box_h = 36 + 24 * len(lines)
    box = pygame.Surface((w - 40, box_h))
    box.set_alpha(215)
    box.fill((14, 16, 24))
    top = screen.get_height() - box_h - 20
    screen.blit(box, (20, top))
    draw_text(screen, font, "Hint  (press H to close)", (34, top + 8), (255, 235, 150))
    for i, line in enumerate(lines):
        draw_text(screen, font, line, (34, top + 32 + 24 * i))


def draw_title(screen, bg, fonts, drops, frame, stars):
    font, big_font, title_font = fonts
    w, h = screen.get_size()
    screen.blit(bg, (0, 0))
    for d in drops:                                  # falling water drops
        d[1] += d[2]
        if d[1] > h:
            d[0], d[1] = random.uniform(0, w), -10
        pygame.draw.rect(screen, (90, 160, 235), (int(d[0]), int(d[1]), 3, 8))
    draw_centered(screen, title_font, "SEEP", 70, (255, 240, 170))
    draw_centered(screen, big_font, "Guide the water. Grow the seeds.", 240, (255, 255, 255))
    y = 320
    for line in ("Draw walls to steer the water into the sand.",
                 "Damp sand makes seeds grow. Too much water drowns them.",
                 "Use less ink to earn more stars."):
        draw_centered(screen, font, line, y, (215, 228, 238))
        y += 28
    if (frame // 30) % 2 == 0:
        draw_centered(screen, big_font, "Press SPACE to start", 460, (255, 235, 150))
    # best stars for each level
    w = screen.get_width()
    draw_centered(screen, font, f"Stars collected: {sum(stars)} of {3 * len(stars)}", 530, (255, 235, 150))
    for lvl in range(len(stars)):
        gx = w // 2 + (lvl - 2) * 150
        for k in range(3):
            pts = star_points(gx + (k - 1) * 28, 580, 11)
            if k < stars[lvl]:
                pygame.draw.polygon(screen, (255, 210, 60), pts)
            pygame.draw.polygon(screen, (150, 160, 175) if k >= stars[lvl] else (255, 235, 150), pts, 2)
        label = f"Level {lvl + 1}"
        draw_text(screen, font, label, (gx - font.size(label)[0] // 2, 598), (170, 185, 200))
    draw_centered(screen, font, "Esc quits     S turns sound on or off", 640, (160, 175, 190), shadow=False)


def draw_win_screen(screen, lv, bg, fonts):
    font, big_font, huge_font = fonts
    screen_w, screen_h = screen.get_size()
    screen.blit(bg, (0, 0))

    draw_centered(screen, huge_font, "Level Completed", 110, (255, 240, 170))

    for i in range(3):
        cx = screen_w // 2 + (i - 1) * 90
        pts = star_points(cx, 250, 34)
        if i < lv["stars"]:
            pygame.draw.polygon(screen, (255, 210, 60), pts)
        pygame.draw.polygon(screen, (255, 235, 150), pts, 3)

    used = lv["ink_max"] - lv["ink"][0]
    draw_centered(screen, font, f"Ink used: {used} of {lv['ink_max']}  (use less ink for more stars)",
                  305, (230, 245, 235), shadow=False)

    if lv["final"]:
        draw_centered(screen, big_font, "All 5 levels done!", 345, (255, 240, 170))
        draw_centered(screen, big_font, "Press N for the title screen", 392, (255, 255, 255))
        draw_centered(screen, font, "R to try this level again", 445, (200, 225, 210), shadow=False)
    else:
        draw_centered(screen, big_font, "Press N for the next level", 360, (255, 255, 255))
        draw_centered(screen, font, "R to try this level again", 408, (200, 225, 210), shadow=False)

    if lv["fact"]:
        y = 490
        for line in wrap_text(font, "Did you know? " + lv["fact"], screen_w - 160):
            draw_centered(screen, font, line, y, (225, 240, 230), shadow=False)
            y += 22


# The controls shown in the panel, longest version first; the first one that fits the window is used.
CONTROLS = [
    [("Left", "draw"), ("Shift+drag", "straight line"), ("Right", "erase"), ("SPACE", "release water"),
     ("Ctrl+Z", "undo"), ("H", "hint"), ("Hold M", "view water flow"), ("R", "restart")],
    [("Left", "draw"), ("Shift+drag", "line"), ("Right", "erase"), ("SPACE", "release"),
     ("Ctrl+Z", "undo"), ("H", "hint"), ("Hold M", "water flow"), ("R", "restart")],
    [("Left", "draw"), ("Right", "erase"), ("SPACE", "release"), ("Ctrl+Z", "undo"),
     ("H", "hint"), ("Hold M", "water flow"), ("R", "restart")],
    [("SPACE", "release"), ("Ctrl+Z", "undo"), ("H", "hint"), ("R", "restart")],
]


def draw_controls(screen, key_font, text_font, y, max_w):
    """Draw the control hints with each key in bold gold, so they are easy to pick out."""
    gap = 12
    for items in CONTROLS:
        widths = [key_font.size(k)[0] + text_font.size(": " + d)[0] for k, d in items]
        if sum(widths) + gap * (len(items) - 1) <= max_w:
            break
    x = 10
    for (key, desc), w in zip(items, widths):
        draw_text(screen, key_font, key, (x, y), (255, 235, 150))
        draw_text(screen, text_font, ": " + desc, (x + key_font.size(key)[0], y), (190, 190, 190))
        x += w + gap


def draw_panel(screen, lv, font, toast_text, key_fonts):
    """The information panel above the game: title, hint, ink, tank and controls."""
    screen_w = screen.get_width()
    pygame.draw.rect(screen, (14, 16, 24), (0, 0, screen_w, PANEL_H))
    pygame.draw.line(screen, (70, 80, 100), (0, PANEL_H - 1), (screen_w, PANEL_H - 1))
    draw_text(screen, font, lv["title"], (10, 8), (255, 235, 150))
    draw_text(screen, font, lv["hint"], (10, 33))
    draw_text(screen, font, "Ink", (10, 60))
    pygame.draw.rect(screen, (40, 46, 62), (42, 67, 162, 12))
    pygame.draw.rect(screen, (90, 170, 230), (43, 68, int(160 * lv["ink"][0] / lv["ink_max"]), 10))
    draw_text(screen, font, f"{lv['ink'][0]}", (212, 60))
    tank = sum(sp["tank"] for sp in lv["spouts"])
    draw_text(screen, font, f"Water tank {tank}", (270, 60))
    draw_text(screen, font, "Seed bars: green = growing, red = drowning", (420, 60), (200, 200, 200))
    if toast_text:
        draw_text(screen, font, toast_text, (10, 86), (150, 255, 150))
    else:
        draw_controls(screen, key_fonts[1], key_fonts[0], 87, screen_w - 14)


def main():
    pygame.init()
    screen = pygame.display.set_mode((W * SCALE, H * SCALE + PANEL_H))
    game = pygame.Surface((W * SCALE, H * SCALE))
    pygame.display.set_caption("Seep")
    clock = pygame.time.Clock()
    font = make_font(18)
    big_font = make_font(40, True)
    huge_font = make_font(76, True)
    title_font = make_font(150, True)
    key_fonts = (make_font(16), make_font(16, True))   # for the control hints
    full = (W * SCALE, H * SCALE + PANEL_H)
    win_bg = make_gradient(full[0], full[1], (18, 58, 50), (40, 120, 84))
    title_bg = make_gradient(full[0], full[1], (8, 12, 28), (28, 70, 110))
    drops = [[random.uniform(0, full[0]), random.uniform(0, full[1]), random.uniform(4, 9)]
             for _ in range(70)]
    folder = os.path.dirname(os.path.abspath(__file__))
    progress_path = os.path.join(folder, "seep_progress.json")
    best_stars = load_progress(progress_path)
    show_hint = False

    sounds = make_sounds()
    sound_on = [True]

    def play(name):
        if sound_on[0] and name in sounds:
            sounds[name].play()

    mode = "title"             # "title" or "play"
    level_index = 0
    lv = LEVELS[level_index]()

    radius = 1.5               # fixed wall thickness (a crisp 3 x 3 block of cells)
    inp = new_input_state()    # smooth-brush and straight-line drawing state
    toast, toast_until = "", 0
    moist_view = False
    frame = 0
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYUP:
                if event.key == pygame.K_m:
                    moist_view = False
            elif event.type == pygame.KEYDOWN:
                k = event.key
                if k == pygame.K_ESCAPE:
                    running = False
                elif k == pygame.K_s:
                    sound_on[0] = not sound_on[0]
                    toast, toast_until = ("Sound on" if sound_on[0] else "Sound off"), frame + 120
                elif mode == "title":
                    if k == pygame.K_SPACE:
                        mode = "play"
                        play("release")
                elif k == pygame.K_m:
                    moist_view = True
                elif k == pygame.K_SPACE and lv["status"] == "playing" and not lv["released"]:
                    lv["released"] = True
                    play("release")
                elif k == pygame.K_h:
                    show_hint = not show_hint
                elif k == pygame.K_z and (event.mod & (pygame.KMOD_CTRL | pygame.KMOD_META)) \
                        and lv["status"] == "playing":
                    undo_stroke(lv)
                elif k == pygame.K_r:
                    lv = LEVELS[level_index]()
                    show_hint = False
                elif k == pygame.K_n and lv["status"] == "won":
                    if lv["final"]:             # finished the last level: back to the title screen
                        mode, level_index = "title", 0
                    else:
                        level_index += 1
                    lv = LEVELS[level_index]()
                    show_hint = False
                elif k == pygame.K_F12:
                    name = time.strftime("buildathon_%Y%m%d_%H%M%S.png")
                    pygame.image.save(screen, os.path.join(folder, name))
                    toast, toast_until = f"Saved {name}", frame + 180

        if mode == "title":
            draw_title(screen, title_bg, (font, big_font, title_font), drops, frame, best_stars)
            pygame.display.flip()
            clock.tick(FPS)
            frame += 1
            continue

        grid, wet = lv["grid"], lv["wet"]

        buttons = pygame.mouse.get_pressed()
        mx, my = pygame.mouse.get_pos()
        gy = my - PANEL_H                       # mouse height inside the game area
        cell = (mx // SCALE, gy // SCALE)

        shift = bool(pygame.key.get_mods() & pygame.KMOD_SHIFT)
        update_drawing(lv, inp, buttons, (mx / SCALE, gy / SCALE), cell, gy >= 0, shift, radius)

        wet &= (grid == SAND) | (grid == CLAY)  # replaced cells are no longer wet soil
        before = [sd["state"] for sd in lv["seeds"]]
        was_playing = lv["status"] == "playing"
        emit_water(lv)
        step(grid, wet)
        update_level(lv)
        for b, sd in zip(before, lv["seeds"]):  # sound effects for what just happened
            if b == "alive" and sd["state"] == "grown":
                play("grow")
            elif b == "alive" and sd["state"] == "dead":
                play("drown")
        if was_playing and lv["status"] == "won":
            play("win")
            if lv["stars"] > best_stars[level_index]:
                best_stars[level_index] = lv["stars"]
                save_progress(progress_path, best_stars)
        elif was_playing and lv["status"] == "lost" and not any(s["state"] == "dead" for s in lv["seeds"]):
            play("lose")
        if lv["status"] == "won":
            lv["won_ticks"] += 1

        if lv["status"] == "won" and lv["won_ticks"] >= WIN_SCREEN_DELAY:
            draw_win_screen(screen, lv, win_bg, (font, big_font, huge_font))
        else:
            image = render_moisture(grid, wet) if moist_view else render(grid, wet, frame)
            small = pygame.surfarray.make_surface(image)
            game.blit(pygame.transform.scale(small, game.get_size()), (0, 0))
            draw_seed_meters(game, lv, font)
            if moist_view:
                draw_text(game, font, "MOISTURE VIEW: bright blue = wet, brown = dry", (10, H * SCALE - 26),
                          (150, 225, 255))
            if inp["anchor"] is not None:       # preview of the straight line being dragged out
                ax, ay = inp["anchor"]
                ex, ey = inp["end"]
                pygame.draw.line(game, (255, 255, 255), (ax * SCALE + SCALE // 2, ay * SCALE + SCALE // 2),
                                 (ex * SCALE + SCALE // 2, ey * SCALE + SCALE // 2), 2)
            if gy >= 0:                         # brush outline so you can see what you will draw
                if inp["prev"][0] is not None and inp["brush"][0] is not None:
                    ox, oy = int(inp["brush"][0][0] * SCALE), int(inp["brush"][0][1] * SCALE)
                else:
                    ox, oy = mx, gy
                pygame.draw.circle(game, (255, 255, 255), (ox, oy), max(2, int(radius * SCALE)), 1)
            screen.blit(game, (0, PANEL_H))
            draw_panel(screen, lv, font, toast if frame < toast_until else "", key_fonts)

            if not lv["released"] and lv["status"] == "playing":
                draw_centered(screen, big_font, "Draw your walls, then press SPACE",
                              PANEL_H + 16, (255, 235, 150))

            if show_hint and lv["status"] == "playing":
                draw_hint(screen, font, lv["tip"])

            if lv["status"] == "lost":
                dim = pygame.Surface(screen.get_size())
                dim.set_alpha(150)
                dim.fill((0, 0, 0))
                screen.blit(dim, (0, 0))
                y = PANEL_H + H * SCALE // 3
                for line in wrap_text(big_font, lv["message"], W * SCALE - 60):
                    draw_centered(screen, big_font, line, y, (255, 130, 130))
                    y += 44

        pygame.display.flip()
        clock.tick(FPS)
        frame += 1

    pygame.quit()


if __name__ == "__main__":
    main()
