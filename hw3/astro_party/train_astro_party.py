import time
import warnings

import math

import numpy as np
import torch as th
from torch import nn
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.vec_env import SubprocVecEnv
from stable_baselines3 import A2C, DDPG, PPO, SAC, TD3

from envs.train_astro_party_env import AstroPartyTrainEnv, decode_action
from envs.eval_astro_party_env import AstroPartyEvalEnv
from models.rusher_bot import rusher_bot_action
from models.sniper_bot import sniper_bot_action

warnings.filterwarnings("ignore")


# ---------------------------------------------------------------- aiming features
# The raw observation has the opponent's offset and velocity, but turning it into
# "how far off is my aim" needs an atan2 and a lead calculation, which an MLP learns
# only roughly. This extractor computes those numbers from the observation and
# appends them to it. It is part of the network, so the grader (which feeds raw
# observations) gets them too; it has to be defined in this file to load there.
HW, HH = 600.0, 400.0          # observation normalisation: x / 600, y / 400
MAX_SPEED, BULLET_SPEED = 260.0, 620.0
CHASE_SPEED = 220.0            # the TA bots lead an ejected pilot by distance / 220 s when chasing it
TURN_STEP = 3.5 / 50           # radians turned per step at full turn rate
PLANET_R = 100.0
MAX_SHOT_TIME = 0.6            # the expert only fires shots that arrive within this many seconds


def heading_error(ax, ay, heading):
    """sin, cos and turn-steps-needed (clipped to +-1) of the angle from the nose to
    the point (ax, ay) relative to the ship. The nose points along (sin, -cos)."""
    err = th.remainder(th.atan2(ax, -ay) - heading + math.pi, 2 * math.pi) - math.pi
    return [th.sin(err), th.cos(err), (err / TURN_STEP).clamp(-1, 1)]


class AimFeatures(BaseFeaturesExtractor):
    """extended=False: the 9 features the submitted model uses (aim error straight at /
    leading the opponent, distance, planet blocking). extended=True adds 8 more for
    copying the chase and planet-flanking moves of the bots (tried later, see my_config)."""

    def __init__(self, observation_space, extended: bool = False):
        self.extended = extended
        super().__init__(observation_space, observation_space.shape[0] + (17 if extended else 9))

    def forward(self, o: th.Tensor) -> th.Tensor:
        dx, dy = o[:, 14] * HW, o[:, 15] * HH                       # opponent - me, in pixels
        ovx = (o[:, 2] + o[:, 16]) * MAX_SPEED                      # opponent velocity
        ovy = (o[:, 3] + o[:, 17]) * MAX_SPEED
        heading = th.atan2(o[:, 5], o[:, 4])
        dist = th.sqrt(dx ** 2 + dy ** 2)
        extra = heading_error(dx, dy, heading)                      # straight at the opponent
        # where the opponent will be when a bullet fired now arrives
        t = dist / BULLET_SPEED
        for _ in range(3):
            ax, ay = dx + ovx * t, dy + ovy * t
            t = th.sqrt(ax ** 2 + ay ** 2) / BULLET_SPEED
        extra += heading_error(ax, ay, heading)
        if self.extended:
            extra += [t / 1.3, (t < MAX_SHOT_TIME).float()]        # bullet flight time (range 1.3 s)
            # where to steer when chasing an ejected pilot
            t_chase = dist / CHASE_SPEED
            extra += heading_error(dx + ovx * t_chase, dy + ovy * t_chase, heading)
        # does the planet block the straight line to the opponent? (closest approach of
        # that segment to the planet centre, in planet radii)
        px, py = -o[:, 0] * HW, -o[:, 1] * HH                       # planet centre - me
        s = ((px * dx + py * dy) / (dist ** 2).clamp(min=1.0)).clamp(0, 1)
        gap = th.sqrt((px - s * dx) ** 2 + (py - s * dy) ** 2) / PLANET_R
        extra += [dist / HW, gap.clamp(max=3.0), (gap < 1.0).float()]
        if self.extended:
            # if it does, the bots orbit the planet towards the opponent: a point 0.7 rad
            # further round, at radius between PLANET_R + 110 and 330
            sx, sy = -px, -py                                       # me - planet centre
            th_me, th_opp = th.atan2(sy, sx), th.atan2(sy + dy, sx + dx)
            side = th.where(th.remainder(th_opp - th_me + math.pi, 2 * math.pi) - math.pi > 0, 1.0, -1.0)
            r = th.sqrt(sx ** 2 + sy ** 2).clamp(PLANET_R + 110, 330.0)
            th_t = th_me + side * 0.7
            extra += heading_error(r * th.cos(th_t) - sx, r * th.sin(th_t) - sy, heading)
        return th.cat([o, th.stack(extra, dim=1)], dim=1)


# ---------------------------------------------------------------- tactical controller
# A hand-written controller, obs(84,) -> action(3,), in the spirit of the TA bots
# (models/sniper_bot.py) but stronger. Duel: shots led along the path predicted for the
# opponent and fired in a small spread, so a bot that dodges a short way ahead can't
# slip all of them; range keeping; flanking round the planet when it blocks the line
# of fire and the opponent is still far. Hunt (the enemy pilot is out): ram or shoot
# it. Flee (ours is out): hide behind the planet. In every mode, dodging simulates
# candidate manoeuvres over the whole flight time of each incoming bullet and
# overrides the steering.
# AceFeatures (below) runs it inside the policy network and PPO fine-tunes the layer on
# top of it. Like any features extractor it has to be defined in this file to load on
# the grader. Units are pixels and seconds; the arena's y axis points down.
DT = 1.0 / 50
TS = 3.5 * DT                                    # radians turned per step at full turn rate
ARENA_W, ARENA_H = 1200.0, 800.0
SHIP_R, ASTRO_R, BULLET_R = 16.0, 9.0, 4.0
THRUST, REV, DRAG = 700.0, 0.5, 0.999            # thrust, reverse-thrust scale, per-step drag
ASTRO_MAX, ASTRO_ACC, ASTRO_DRAG = 110.0, 380.0, 0.995
PX, PY = 600.0, 400.0                            # planet centre (radius PLANET_R)
NOSE = 20.0                                      # bullets leave from the nose


def _build_walls():
    """The cover bars as (centre x, centre y, half width, half height), as in envs/game.py."""
    centers = [(140, 130), (140, 670), (1060, 130), (1060, 670), (600, 40), (600, 760)]
    hw, hh, t = 50.0, 33.0, 5.0
    walls = []
    for cx, cy in centers:
        walls += [(cx, cy - hh, hw, t), (cx, cy + hh, hw, t), (cx - hw, cy, t, hh),
                  (cx + hw, cy, t, hh), (cx, cy, hw, t), (cx, cy, t, hh)]
    return np.array(walls, dtype=np.float64)


WALLS = _build_walls()


def wrap(a):
    """Angle wrapped to [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


def intercept_time(dx, dy, vx, vy, speed):
    """Earliest time at which a shot at `speed` from the origin can meet a target at
    (dx, dy) moving at (vx, vy), or None."""
    a = vx * vx + vy * vy - speed * speed
    b = 2 * (dx * vx + dy * vy)
    c = dx * dx + dy * dy
    if abs(a) < 1e-9:
        return c / max(-b, 1e-9) if b < 0 else None
    disc = b * b - 4 * a * c
    if disc < 0:
        return None
    sq = math.sqrt(disc)
    ts = [t for t in ((-b - sq) / (2 * a), (-b + sq) / (2 * a)) if t > 0]
    return min(ts) if ts else None


def seg_circle_blocked(ax, ay, bx, by, cx, cy, r):
    """Does the segment a->b pass within r of (cx, cy)?"""
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return math.hypot(ax - cx, ay - cy) < r
    t = min(max(((cx - ax) * dx + (cy - ay) * dy) / L2, 0.0), 1.0)
    return math.hypot(ax + t * dx - cx, ay + t * dy - cy) < r


def seg_walls_blocked(ax, ay, bx, by, pad):
    """Does the segment a->b cross any cover bar (grown by pad)? Slab test on all bars at once."""
    dx, dy = bx - ax, by - ay
    cx, cy, hw, hh = WALLS[:, 0], WALLS[:, 1], WALLS[:, 2] + pad, WALLS[:, 3] + pad
    t0 = np.zeros(len(WALLS))
    t1 = np.ones(len(WALLS))
    ok = np.ones(len(WALLS), dtype=bool)
    for o, d, lo, hi in ((ax, dx, cx - hw, cx + hw), (ay, dy, cy - hh, cy + hh)):
        if abs(d) < 1e-9:
            ok &= (o >= lo) & (o <= hi)
        else:
            u0, u1 = (lo - o) / d, (hi - o) / d
            t0 = np.maximum(t0, np.minimum(u0, u1))
            t1 = np.minimum(t1, np.maximum(u0, u1))
    return bool(np.any(ok & (t0 <= t1)))


def line_clear(ax, ay, bx, by, asteroids, pad=BULLET_R):
    """Is the segment a->b clear of the planet, the cover bars and `asteroids` (grown by pad)?"""
    if seg_circle_blocked(ax, ay, bx, by, PX, PY, PLANET_R + pad):
        return False
    if seg_walls_blocked(ax, ay, bx, by, pad):
        return False
    for cx, cy, r in asteroids:
        if seg_circle_blocked(ax, ay, bx, by, cx, cy, r + pad):
            return False
    return True


def ray_block_time(x, y, vx, vy):
    """Seconds until a bullet at (x, y) moving (vx, vy) hits the planet or a cover bar,
    or leaves the arena (asteroids are ignored: they move)."""
    sp = math.hypot(vx, vy)
    if sp < 1e-6:
        return 0.0
    ux, uy = vx / sp, vy / sp
    best = math.inf
    for o, u, hi in ((x, ux, ARENA_W), (y, uy, ARENA_H)):
        if u > 1e-9:
            best = min(best, (hi - o) / u)
        elif u < -1e-9:
            best = min(best, -o / u)
    ox, oy = x - PX, y - PY
    b = 2 * (ux * ox + uy * oy)
    c = ox * ox + oy * oy - (PLANET_R + BULLET_R) ** 2
    disc = b * b - 4 * c
    if disc >= 0:
        sq = math.sqrt(disc)
        for t in ((-b - sq) / 2, (-b + sq) / 2):
            if t >= 0:
                best = min(best, t)
                break
    cx, cy, hw, hh = WALLS[:, 0], WALLS[:, 1], WALLS[:, 2], WALLS[:, 3]
    tmin = np.full(len(WALLS), -np.inf)
    tmax = np.full(len(WALLS), np.inf)
    ok = np.ones(len(WALLS), dtype=bool)
    for o, u, lo, hi in ((x, ux, cx - hw, cx + hw), (y, uy, cy - hh, cy + hh)):
        if abs(u) < 1e-9:
            ok &= (o >= lo) & (o <= hi)
        else:
            a1, a2 = (lo - o) / u, (hi - o) / u
            tmin = np.maximum(tmin, np.minimum(a1, a2))
            tmax = np.minimum(tmax, np.maximum(a1, a2))
    hit = ok & (tmin <= tmax) & (tmax >= 0)
    if hit.any():
        best = min(best, float(np.maximum(tmin[hit], 0).min()))
    return best / sp


class State:
    """The parts of an observation the controller uses, back in pixels (layout: envs/game.py)."""

    def __init__(self, o):
        o = np.asarray(o, dtype=np.float64)
        self.px, self.py = o[0] * HW + HW, o[1] * HH + HH
        self.vx, self.vy = o[2] * MAX_SPEED, o[3] * MAX_SPEED
        self.ang = math.atan2(o[5], o[4])
        self.ammo = int(round(o[8] * 3))
        self.laser = o[10] > 0.5
        self.ready = o[11] > 0.5
        self.astro = o[12] > 0.5
        self.ox, self.oy = self.px + o[14] * HW, self.py + o[15] * HH
        self.ovx, self.ovy = self.vx + o[16] * MAX_SPEED, self.vy + o[17] * MAX_SPEED
        self.oang = self.ang + math.atan2(o[19], o[18])
        self.opp_alive = o[20] > 0.5
        self.opp_astro = o[21] > 0.5
        self.asteroids = [(self.px + o[26 + 3 * k] * HW, self.py + o[27 + 3 * k] * HH, o[28 + 3 * k] * HW)
                          for k in range(4)]

        def bullets(base):
            out = []
            for k in range(4):
                b = base + 5 * k
                if o[b + 4] > 0.5:
                    out.append((self.px + o[b] * HW, self.py + o[b + 1] * HH,
                                o[b + 2] * BULLET_SPEED, o[b + 3] * BULLET_SPEED))
            return out

        self.my_bullets = bullets(44)
        self.enemy_bullets = bullets(64)
        self.dist = math.hypot(self.ox - self.px, self.oy - self.py)


# Stand-off bands (near, far) of the TA bots' two styles, rusher and sniper: used to
# predict where an opponent that flies like them will be when our bullet arrives.
BOT_STYLES = ((120.0, 260.0), (380.0, 620.0))


def predict_path(s, near, far, K):
    """Opponent positions for the next K ticks if it flies like a TA bot with this
    stand-off band: it turns toward its lead aim at us and thrusts by distance band,
    while we keep our current velocity. Returns (K, 2)."""
    x, y, vx, vy, a = s.ox, s.oy, s.ovx, s.ovy, s.oang
    mx, my, mvx, mvy = s.px, s.py, s.vx, s.vy
    out = np.empty((K, 2))
    for k in range(K):
        dx, dy = mx - x, my - y
        dist = math.hypot(dx, dy)
        t = intercept_time(dx, dy, mvx, mvy, BULLET_SPEED) or dist / BULLET_SPEED
        err = wrap(math.atan2(dx + mvx * t, -(dy + mvy * t)) - a)
        turn = max(-1.0, min(1.0, err / TS))
        speed = math.hypot(vx, vy)
        if dist > far:
            thr = 1.0 if abs(err) < 0.6 else 0.2
        elif dist < near:
            thr = -1.0 if abs(err) < 1.2 else 0.0
        else:
            thr = -0.6 if speed > 140 else 0.15
        a += turn * TS
        acc = THRUST * (thr if thr >= 0 else thr * REV) * DT
        vx += math.sin(a) * acc
        vy -= math.cos(a) * acc
        sp = math.hypot(vx, vy)
        if sp > MAX_SPEED:
            vx, vy = vx * MAX_SPEED / sp, vy * MAX_SPEED / sp
        vx, vy = vx * DRAG, vy * DRAG
        x = min(max(x + vx * DT, SHIP_R), ARENA_W - SHIP_R)
        y = min(max(y + vy * DT, SHIP_R), ARENA_H - SHIP_R)
        out[k] = (x, y)
        mx, my = mx + mvx * DT, my + mvy * DT
    return out


def path_intercept(nx, ny, path):
    """First tick k at which a bullet fired now from (nx, ny) can be where the path is:
    |path[k] - nose| = BULLET_SPEED * DT * (k + 1). Returns (aim point, tick) or None."""
    k = np.arange(1, len(path) + 1)
    f = np.hypot(path[:, 0] - nx, path[:, 1] - ny) - BULLET_SPEED * DT * k
    idx = np.flatnonzero(f <= 0)
    if len(idx) == 0:
        return None
    i = int(idx[0])
    return (float(path[i, 0]), float(path[i, 1])), i + 1


# Candidate manoeuvres for dodging: every pair of turn rate and thrust below
TURNS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
THRUSTS = np.array([1.0, 0.5, 0.0, -1.0])
CAND = np.array([(t, f) for t in TURNS for f in THRUSTS])


class Ace:
    """The tactical controller: Ace()(obs) -> action. A pure function of the observation."""

    def __init__(self, d_min=480.0, d_max=650.0, aim_lat=9.0, spread=24.0, t_max=1.8,
                 threat_t=1.6, threat_miss=70.0, safe_gap=10.0, w_turn=4.0, w_thr=2.0,
                 hunt_aim_lat=5.0, hunt_spread=12.0, orbit_gap=14.0, orbit_lead=0.55,
                 closing_speed=60.0, merge_px=14.0, cover_px=18.0):
        self.d_min, self.d_max = d_min, d_max                    # stand-off band (px)
        self.aim_lat, self.spread = aim_lat, spread              # fire tolerance, volley spread (px at the target)
        self.t_max = t_max                                       # longest bullet flight we shoot for (s)
        self.threat_t, self.threat_miss = threat_t, threat_miss  # bullets that count as threats (s, px)
        self.safe_gap = safe_gap                                 # clearance a dodge must keep (px)
        self.w_turn, self.w_thr = w_turn, w_thr                  # dodge: cost of leaving the planned manoeuvre
        self.hunt_aim_lat, self.hunt_spread = hunt_aim_lat, hunt_spread
        self.orbit_gap, self.orbit_lead = orbit_gap, orbit_lead  # hunt round the planet (px, rad)
        self.closing_speed = closing_speed                       # approach speed (px/s) of a rusher-like opponent
        self.merge_px, self.cover_px = merge_px, cover_px        # volley: aim points that count as the same / covered

    def __call__(self, obs):
        s = State(obs)
        if not s.opp_alive:
            return np.array([0.0, 0.0, -1.0], dtype=np.float32)
        if s.astro:
            turn, thrust, fire = self.flee(s)
        elif s.opp_astro:
            turn, thrust, fire = self.hunt(s)
        else:
            turn, thrust, fire = self.duel(s)
        turn, thrust = self.dodge(s, turn, thrust)
        return np.array([turn, thrust, 1.0 if fire else -1.0], dtype=np.float32)

    # ------------------------------------------------------------ aiming
    def aim(self, s, tx, ty, tvx, tvy, lateral=0.0):
        """Turn command and post-turn heading error to hit (tx, ty) moving (tvx, tvy),
        offset sideways by `lateral` px at the intercept. Returns (turn, err_after, t, dist, aim point)."""
        hx, hy = math.sin(s.ang), -math.cos(s.ang)
        nx, ny = s.px + NOSE * hx, s.py + NOSE * hy
        dx, dy = tx - nx, ty - ny
        t = intercept_time(dx, dy, tvx, tvy, BULLET_SPEED)
        if t is None:
            t = math.hypot(dx, dy) / BULLET_SPEED
        ax, ay = dx + tvx * t, dy + tvy * t
        d = math.hypot(ax, ay)
        if lateral and d > 1e-6:
            ax, ay = ax + (-ay / d) * lateral, ay + (ax / d) * lateral
        err = wrap(math.atan2(ax, -ay) - s.ang)
        turn = max(-1.0, min(1.0, err / TS))
        return turn, err - turn * TS, t, d, (nx + ax, ny + ay)

    def volley_offset(self, s, tx, ty, tvx, tvy, spread):
        """Lateral offset (px at the target) for the next shot: one at the lead point,
        then one each side, judged from where our bullets already in flight will pass.
        None when all three are covered."""
        lx, ly = tx - s.px, ty - s.py
        L = math.hypot(lx, ly) or 1.0
        perp = (-ly / L, lx / L)
        covered = []
        for bx, by, bvx, bvy in s.my_bullets:
            rx, ry = bx - tx, by - ty
            rvx, rvy = bvx - tvx, bvy - tvy
            v2 = rvx * rvx + rvy * rvy
            if v2 < 1e-6:
                continue
            t = -(rx * rvx + ry * rvy) / v2
            if t <= 0:
                continue
            cx, cy = rx + rvx * t, ry + rvy * t
            if math.hypot(cx, cy) < 3 * spread:
                covered.append(cx * perp[0] + cy * perp[1])
        if not covered:
            return 0.0
        options = [0.0, spread, -spread]
        gaps = [min(abs(o - c) for c in covered) for o in options]
        best = int(np.argmax(gaps))
        return options[best] if gaps[best] > spread * 0.5 else None

    # ------------------------------------------------------------ modes
    def duel(self, s):
        tx, ty = s.ox, s.oy
        if s.laser:
            # the laser is instant: aim straight at the target
            dx, dy = tx - s.px, ty - s.py
            err = wrap(math.atan2(dx, -dy) - s.ang)
            turn = max(-1.0, min(1.0, err / TS))
            after = err - turn * TS
            hx, hy = math.sin(s.ang + turn * TS), -math.cos(s.ang + turn * TS)
            clear = line_clear(s.px + NOSE * hx, s.py + NOSE * hy, tx, ty, s.asteroids, pad=0.0)
            fire = s.ready and clear and abs(after) < math.atan2(10.0, max(s.dist, 1.0))
        else:
            turn, fire = self.duel_shot(s)
        speed = math.hypot(s.vx, s.vy)
        if not line_clear(s.px, s.py, tx, ty, [], pad=0.0):
            if s.dist >= self.d_min:
                # the planet or a cover bar is in the way: orbit the planet towards the target
                fx, fy = self.flank_point(s)
                ferr = wrap(math.atan2(fx - s.px, -(fy - s.py)) - s.ang)
                turn = max(-1.0, min(1.0, ferr / TS))
                thrust = 1.0 if abs(ferr) < 0.6 else (0.3 if speed < 120 else 0.0)
                return turn, thrust, False
            # in the way, but the opponent is already inside our stand-off band: going
            # round would meet it at point-blank range, where whoever fires first wins
            # (against our earlier RL models this lost ~25% of games). Hold the range
            # instead, nose on the target, and let it come round to us.
            fire = False
        # range keeping: thrust along the nose, which points at the target
        heading_err = abs(wrap(math.atan2(tx - s.px, -(ty - s.py)) - s.ang))
        if s.dist > self.d_max:
            thrust = 1.0 if heading_err < 0.6 else 0.2
        elif s.dist < self.d_min:
            thrust = -1.0 if heading_err < 1.2 else 0.0
        else:
            thrust = -0.6 if speed > 140 else 0.1
        return turn, thrust, fire

    def duel_shot(self, s):
        """Turn and fire for the next shot. Aim points, in order: where the opponent will
        be if it flies like the TA bot it most resembles (rusher if it is closing in fast,
        sniper otherwise), either side of that, and where it will be at constant velocity.
        Fire at the first one no bullet of ours in flight already covers."""
        K = int(self.t_max / DT)
        cv = np.stack([s.ox + s.ovx * DT * np.arange(1, K + 1), s.oy + s.ovy * DT * np.arange(1, K + 1)], axis=1)
        rx, ry = s.ox - s.px, s.oy - s.py
        radial = ((s.ovx - s.vx) * rx + (s.ovy - s.vy) * ry) / max(s.dist, 1.0)
        rusher_like = s.dist < BOT_STYLES[1][1] and radial < -self.closing_speed
        style = BOT_STYLES[0] if rusher_like else BOT_STYLES[1]
        guesses = [predict_path(s, *style, K), cv]
        # our bullets already flying, over the same ticks
        k = np.arange(1, K + 1) * DT
        flying = [np.stack([bx + bvx * k, by + bvy * k], axis=1) for bx, by, bvx, bvy in s.my_bullets]
        hx, hy = math.sin(s.ang), -math.cos(s.ang)
        nx, ny = s.px + NOSE * hx, s.py + NOSE * hy
        targets = []
        for path in guesses:
            hit = path_intercept(nx, ny, path)
            if hit is not None:
                targets.append((hit[0], hit[1], path))
        if not targets:
            return self.aim(s, s.ox, s.oy, s.ovx, s.ovy)[0], False
        # the spread: either side of the likeliest guess, right after it
        (px0, py0), k0, p0 = targets[0]
        ax, ay = px0 - nx, py0 - ny
        L = math.hypot(ax, ay) or 1.0
        sides = []
        for side in (1.0, -1.0):
            shifted = p0 + np.array([-ay / L, ax / L]) * side * self.spread
            sides.append(((px0 - ay / L * side * self.spread, py0 + ax / L * side * self.spread), k0, shifted))
        targets = targets[:1] + sides + targets[1:]
        chosen, used = None, []
        for (gx, gy), _, path in targets:
            if any(math.hypot(gx - ux, gy - uy) < self.merge_px for ux, uy in used):
                continue
            used.append((gx, gy))
            covered = any(np.min(np.hypot(f[:, 0] - path[:, 0], f[:, 1] - path[:, 1])) < self.cover_px
                          for f in flying)
            if not covered:
                chosen = (gx, gy)
                break
        if chosen is None:
            # everything is covered: keep pointing at the likeliest aim point
            (gx, gy), _, _ = targets[0]
            err = wrap(math.atan2(gx - nx, -(gy - ny)) - s.ang)
            return max(-1.0, min(1.0, err / TS)), False
        gx, gy = chosen
        err = wrap(math.atan2(gx - nx, -(gy - ny)) - s.ang)
        turn = max(-1.0, min(1.0, err / TS))
        after = err - turn * TS
        d = math.hypot(gx - nx, gy - ny)
        fire = False
        if s.ready and s.ammo > 0 and len(s.my_bullets) < 4 and abs(after) < math.atan2(self.aim_lat, max(d, 1.0)):
            hx2, hy2 = math.sin(s.ang + turn * TS), -math.cos(s.ang + turn * TS)
            fire = line_clear(s.px + NOSE * hx2, s.py + NOSE * hy2, gx, gy, s.asteroids)
        return turn, fire

    def flank_point(self, s):
        """A point further round the planet towards the opponent, at a safe orbit."""
        sx, sy = s.px - PX, s.py - PY
        ox, oy = s.ox - PX, s.oy - PY
        th_s, th_o = math.atan2(sy, sx), math.atan2(oy, ox)
        direction = 1.0 if wrap(th_o - th_s) > 0 else -1.0
        r = min(max(math.hypot(sx, sy), PLANET_R + 110), 330.0)
        angle = th_s + direction * 0.7
        return PX + r * math.cos(angle), PY + r * math.sin(angle)

    def hunt(self, s):
        tx, ty, tvx, tvy = s.ox, s.oy, s.ovx, s.ovy
        fire = False
        turn_a = None
        if s.ready and (s.ammo > 0 or s.laser) and len(s.my_bullets) < 4:
            off = self.volley_offset(s, tx, ty, tvx, tvy, self.hunt_spread)
            if off is not None:
                turn_a, after, t, d, (ix, iy) = self.aim(s, tx, ty, tvx, tvy, off)
                if abs(after) < math.atan2(self.hunt_aim_lat, max(d, 1.0)) and t < self.t_max:
                    hx, hy = math.sin(s.ang + turn_a * TS), -math.cos(s.ang + turn_a * TS)
                    fire = line_clear(s.px + NOSE * hx, s.py + NOSE * hy, ix, iy, s.asteroids)
        # ram: steer at where the pilot will be; if the planet hides it, slide round the
        # planet's surface (a wide orbit is no faster in angle than the pilot hugging it)
        if line_clear(s.px, s.py, tx, ty, [], pad=ASTRO_R):
            closing = max(150.0, math.hypot(s.vx, s.vy))
            t_r = s.dist / closing
            gx, gy = tx + tvx * t_r, ty + tvy * t_r
        else:
            th_me = math.atan2(s.py - PY, s.px - PX)
            th_t = math.atan2(ty - PY, tx - PX)
            dth = wrap(th_t - th_me)
            side = 1.0 if dth > 0 else -1.0
            r_orb = PLANET_R + SHIP_R + self.orbit_gap
            th_g = th_me + side * min(abs(dth), self.orbit_lead)
            gx, gy = PX + r_orb * math.cos(th_g), PY + r_orb * math.sin(th_g)
        err = wrap(math.atan2(gx - s.px, -(gy - s.py)) - s.ang)
        turn = max(-1.0, min(1.0, err / TS))
        thrust = 1.0 if abs(err) < 0.7 else 0.25
        if fire:
            turn = turn_a
        return turn, thrust, fire

    def flee(self, s):
        # hide on the far side of the planet from the opponent
        ux, uy = PX - s.ox, PY - s.oy
        n = math.hypot(ux, uy) or 1.0
        hx, hy = PX + ux / n * (PLANET_R + 45), PY + uy / n * (PLANET_R + 45)
        if line_clear(s.ox, s.oy, s.px, s.py, [], pad=0.0):
            tx, ty = hx - s.px, hy - s.py
        else:
            tx, ty = s.px - s.ox, s.py - s.oy
        err = wrap(math.atan2(tx, -ty) - s.ang)
        turn = max(-1.0, min(1.0, err / TS))
        thrust = 1.0 if abs(err) < 0.9 else 0.3
        return turn, thrust, False

    # ------------------------------------------------------------ dodging
    def threats(self, s):
        """Incoming objects that could hit us: (x, y, vx, vy, hit radius, lifetime in s)."""
        r_me = ASTRO_R if s.astro else SHIP_R
        out = []
        for bx, by, bvx, bvy in s.enemy_bullets:
            rx, ry = bx - s.px, by - s.py
            rvx, rvy = bvx - s.vx, bvy - s.vy
            v2 = rvx * rvx + rvy * rvy
            if v2 < 1e-6:
                continue
            t = -(rx * rvx + ry * rvy) / v2
            life = ray_block_time(bx, by, bvx, bvy)
            if t < 0 or t > min(self.threat_t, life):
                continue
            if math.hypot(rx + rvx * t, ry + rvy * t) < r_me + BULLET_R + self.threat_miss:
                out.append((bx, by, bvx, bvy, r_me + BULLET_R, life))
        if s.astro and s.opp_alive and not s.opp_astro:
            # the hunting ship can ram us
            out.append((s.ox, s.oy, s.ovx, s.ovy, r_me + SHIP_R, 3.0))
        return out

    def dodge(self, s, pref_turn, pref_thrust):
        """Keep the planned (turn, thrust) if it stays clear of every threat; otherwise the
        candidate manoeuvre closest to the plan that does, or failing that the one that
        keeps the most clearance. Each is simulated until the last threat expires."""
        threats = self.threats(s)
        if not threats:
            return pref_turn, pref_thrust
        horizon_s = min(max(min(t[5], self.threat_t) for t in threats) + 0.1, self.threat_t + 0.1)
        H = max(4, int(horizon_s / DT))
        cand = np.vstack([CAND, [[pref_turn, pref_thrust]]])
        n = len(cand)
        astro = s.astro
        acc_mag = ASTRO_ACC if astro else THRUST
        vmax = ASTRO_MAX if astro else MAX_SPEED
        drag = ASTRO_DRAG if astro else DRAG
        r_me = ASTRO_R if astro else SHIP_R
        acc = np.where(cand[:, 1] >= 0, cand[:, 1], cand[:, 1] * REV) * acc_mag * DT
        x = np.full(n, s.px)
        y = np.full(n, s.py)
        vx = np.full(n, s.vx)
        vy = np.full(n, s.vy)
        P = np.empty((H, n, 2))
        for k in range(H):
            a = s.ang + cand[:, 0] * TS * (k + 1)
            vx = vx + np.sin(a) * acc
            vy = vy - np.cos(a) * acc
            sp = np.hypot(vx, vy)
            scale = np.where(sp > vmax, vmax / np.maximum(sp, 1e-9), 1.0) * drag
            vx, vy = vx * scale, vy * scale
            x = np.clip(x + vx * DT, r_me, ARENA_W - r_me)
            y = np.clip(y + vy * DT, r_me, ARENA_H - r_me)
            P[k, :, 0], P[k, :, 1] = x, y
        steps = np.arange(1, H + 1) * DT
        clearance = np.full(n, np.inf)
        for bx, by, bvx, bvy, hit_r, life in threats:
            B = np.stack([bx + bvx * steps, by + bvy * steps], axis=1)       # (H, 2)
            d = np.hypot(P[:, :, 0] - B[:, None, 0], P[:, :, 1] - B[:, None, 1]) - hit_r
            d[steps > life] = np.inf
            clearance = np.minimum(clearance, d.min(axis=0))
        pref_pen = 0.01 * (self.w_turn * np.abs(cand[:, 0] - pref_turn) + self.w_thr * np.abs(cand[:, 1] - pref_thrust))
        safe = clearance >= self.safe_gap
        if safe[-1]:
            return pref_turn, pref_thrust
        if safe.any():
            cost = pref_pen.copy()
            cost[~safe] = np.inf
            best = int(np.argmin(cost))
        else:
            best = int(np.argmax(clearance - pref_pen))
        return float(cand[best, 0]), float(cand[best, 1])


class AceFeatures(BaseFeaturesExtractor):
    """The raw observation (84) followed by the tactical controller's action for it (3).
    The controller is plain Python, about 1 ms per observation, so its actions are
    cached by observation: PPO's update epochs revisit the last rollout's observations."""

    def __init__(self, observation_space):
        super().__init__(observation_space, observation_space.shape[0] + 3)
        self.ace = Ace()
        self.cache = {}

    def forward(self, obs: th.Tensor) -> th.Tensor:
        if len(self.cache) > 50_000:
            self.cache.clear()
        actions = []
        for row in obs.detach().cpu().numpy():
            key = row.tobytes()
            action = self.cache.get(key)
            if action is None:
                action = self.cache[key] = self.ace(row)
            actions.append(action)
        return th.cat([obs, th.as_tensor(np.stack(actions), device=obs.device)], dim=1)


def init_ace_head(model):
    """Make the policy play exactly like the controller: the action layer (on top of
    AceFeatures, with net_arch pi=[]) copies the controller's action, the last 3
    features, and ignores the rest. PPO then fine-tunes this layer."""
    layer = model.policy.action_net
    with th.no_grad():
        layer.weight.zero_()
        layer.bias.zero_()
        n = layer.weight.shape[1]
        for i in range(3):
            layer.weight[i, n - 3 + i] = 1.0


# Set hyper params (configurations) for training
#
# The submitted model (models/model_astro_party.zip) comes from the config below, as is:
# the tactical controller as the policy's features extractor (AceFeatures), the action
# layer set to pass its action through (init_ace_head), then PPO fine-tuning of that
# layer and the value network against rusher_bot, sniper_bot and earlier models of ours,
# on the game-event reward only (shaping False). It is the run's best checkpoint by
# evaluate() (seeds 5000-5099, outside the public test seeds): epoch 6, saved as
# models/model_astro_party_ppo_ace_v2.zip, which also held up on seeds 2000-2199.
#
# Earlier approach, not submitted (best ~73% vs rusher_bot, ~60% vs sniper_bot):
# behaviour cloning of sniper_bot, then PPO, then self-play. It came from a chain of
# runs, each continuing from the previous one through init_model, all with start "bc",
# shaping True, value_warmup_epochs 0, expert_coef_start 0, learning_rate 1e-4,
# clip_range 0.1, n_epochs 5, ent_coef 0, policy_kwargs = dict(features_extractor_class=
# AimFeatures, features_extractor_kwargs=dict(extended=False), net_arch=dict(pi=[512, 512,
# 512], vf=[512, 512])), select_on "both", eval_episode_num 40, eval_rusher_episodes 40,
# eval_passive True, except where noted:
#   1. ppo_bc_v2  init_model None (BC + DAgger, then PPO), mix rusher 0.3 / sniper 0.7,
#                 value_warmup_epochs 1, expert_coef_start 0.02, DANGER_PENALTY -0.05,
#                 no "pool" in the mix -> checkpoint saved at epoch 19
#   2. ppo_bc_v3  init_model = stage 1 epoch 19, mix rusher 0.6 / sniper 0.4,
#                 value_warmup_epochs 0, expert_coef_start 0 -> epoch 2
#   3. ppo_bc_v4  init_model = stage 2 epoch 2, DANGER_PENALTY -0.15 -> epochs 16 and 26
#   4. ppo_sp_v1  init_model = stage 3 epoch 26, mix rusher 0.35 / sniper 0.35 / pool 0.3,
#                 pool_init the stage 1-3 checkpoints, add_every 5 -> 6 epochs (_last)
#   5. ppo_sp_v2  init_model = stage 4 _last, the same mix, pool_init also with
#                 ppo_sp_v1 pool5 -> the pool snapshot at epoch 20
#                 (models/model_astro_party_ppo_sp_v2_pool20.zip)
# Stages 1-5 used the defaults in envs/train_astro_party_env.py (sniper_bot as the
# expert, EJECTED_PENALTY = -EJECT_REWARD, RANGE_BONUS 0), timesteps_per_epoch 250_000.
#
# Tried after that, not better on rusher_bot (~70-78% vs ~75%):
#   ppo_rush_v1  from stage 3 epoch 16, mix rusher 0.8 / sniper 0.2, select_on "rusher",
#                eval_rusher_episodes 100, DANGER_PENALTY -0.3, EJECTED_PENALTY -30, RANGE_BONUS 0.01
#   ppo_rbc_v2   as ppo_rush_v1 but from scratch (BC + PPO, dagger_iters 6, epochs 40,
#                value_warmup_epochs 1, expert_coef_start 0.02), expert RuleBot(near=500,
#                far=500, fire_tol=1.2, max_shot_time=0.6), AimFeatures(extended=True)
my_config = {
    "run_id": "ppo_ace_v2",
    # Continue from a saved model (its weights and hyper-parameters) instead of starting fresh
    "init_model": None,
    # How a fresh model starts (ignored with init_model): "ace" = the tactical controller,
    # through AceFeatures in policy_kwargs and init_ace_head(); "bc" = behaviour cloning,
    # see "bc"; "scratch" = random weights
    "start": "ace",
    "start_stage": 0,
    # Behaviour cloning before RL (the TAs allow non-RL operations on the policy): the
    # policy first learns to copy the expert's actions (EXPERT_BOT in envs/train_astro_party_env.py;
    # DAgger: the expert flies first, then the policy flies and the expert labels what it
    # would have done), then PPO improves on it. Used with start "bc".
    "bc": {
        "expert_steps": 200_000,  # transitions with the expert flying ship1
        "dagger_iters": 4,        # rounds of: the policy flies, the expert labels, retrain
        "dagger_steps": 100_000,  # transitions per round
        "epochs": 30,             # passes over the whole dataset after each round
        "batch_size": 2048,
        "lr": 1e-3,
        "log_std": -1.0,          # exploration noise for PPO afterwards (std ~0.37 instead of 1)
    },
    "value_warmup_epochs": 1,     # first PPO epochs train only the value network, so the
                                  # untrained critic can't wreck the starting policy
    # Expert-action shaping (see EXPERT_COEF in envs/train_astro_party_env.py): starts at
    # expert_coef_start and decays linearly to 0 by epoch expert_anneal_epochs
    "expert_coef_start": 0.0,
    "expert_anneal_epochs": 20,
    # False: only the game-event rewards, no shaping terms (see envs/train_astro_party_env.py)
    "shaping": False,
    "algorithm": PPO,
    "algorithm_kwargs": {
        "n_steps": 1024,          # per env, so 10 envs -> 10240 transitions per update
        "batch_size": 1024,
        "n_epochs": 5,
        "gamma": 0.995,           # a duel lasts up to 1500 steps, so look further ahead than 0.99
        "learning_rate": 5e-5,    # small steps: fine-tuning a policy that already wins, not learning from scratch
        "clip_range": 0.1,
        "target_kl": 0.02,        # stop an update early if the policy moves too far
        "ent_coef": 0.0,
        "policy_kwargs": dict(
            features_extractor_class=AceFeatures,
            # no hidden layers on the policy side: the action layer sits right on top of
            # the controller's action (init_ace_head); the value network gets 2 x 256
            net_arch=dict(pi=[], vf=[256, 256]),  # ~90k parameters (limit: 2M)
            log_std_init=-2.0,    # exploration noise std ~0.14, small enough not to spoil the aim
        ),
    },
    "policy_network": "MlpPolicy",
    "save_path": "models/model_astro_party_ppo_ace_v2",  # copy the best run to models/model_astro_party.zip to submit
    "num_train_envs": 10,
    # Curriculum: the opponent mix for each stage, and the eval win rate against
    # `promote_on` that moves training on to the next stage. (A passive first stage
    # taught the agent to charge in, which the real bots punish, so it is not used.)
    # "pool" = a past snapshot of our own model (self-play), see "self_play".
    "stages": [
        {"mix": {"rusher": 0.4, "sniper": 0.4, "pool": 0.2}, "promote_on": None, "promote_at": None},
    ],
    # Self-play: the opponent pool starts with these checkpoints, and a snapshot of the
    # model being trained is added every `add_every` epochs. Peers in the round robin
    # won't play like the two TA bots; earlier models of ours add other styles.
    "self_play": {
        "pool_init": [
            "models/model_astro_party_ppo_ace_v2_ep0.zip",     # the controller before fine-tuning
            "models/model_astro_party_ppo_sp_v2_pool20.zip",   # the BC + PPO + self-play model (not submitted)
            "models/model_astro_party_ppo_bc_v4_ep26.zip",     # an earlier BC + PPO model (not submitted)
        ],
        "add_every": 4,
    },
    "epoch_num": 12,
    "timesteps_per_epoch": 200_000,
    "eval_episode_num": 100,  # per bot, for the other bots
    # Duels against rusher_bot per evaluation, and what picks the best checkpoint:
    # "both" = rusher + sniper win rate, "rusher" = rusher alone (the 90% medium baseline;
    # use 100 duels then, so the choice is less of a coin flip)
    "eval_rusher_episodes": 100,
    "eval_passive": False,   # also evaluate against passive_bot_action (a target that never fires)
    "select_on": "both",
}


def passive_bot_action(obs):
    """rusher_bot that never fires: a moving, dodging target to learn aiming on."""
    action = rusher_bot_action(obs)
    action[2] = -1.0
    return action


OPPONENTS = {"passive": passive_bot_action, "rusher": rusher_bot_action, "sniper": sniper_bot_action}

# Who your opponent is during training is entirely up to you -- the rusher bot
# below (the medium baseline) is just the default. eval_astro_party.py grades you
# against models/rusher_bot.py (medium) and models/sniper_bot.py (strong).
# Point `opponent_fn` at anything with
# the same obs(84,) -> action(3,) signature: a different heuristic, a frozen
# snapshot of your own model that you reload yourself partway through
# training (self-play), a pool of past snapshots, etc. You can also ignore
# this file's structure entirely and write your own training loop -- the
# only thing that's graded is the model you end up saving to
# my_config["save_path"].
class PolicyOpponent:
    """A frozen saved model used as an opponent (self-play). The model is loaded on
    first use, inside the env's own process."""

    def __init__(self, path):
        self.path = path
        self.model = None

    def __call__(self, obs):
        if self.model is None:
            # One thread per env process: ten processes each spawning a full thread pool
            # for a single small forward pass mostly fight over the cores
            th.set_num_threads(1)
            self.model = PPO.load(self.path, device="cpu")
        return self.model.predict(obs, deterministic=True)[0]


class MixedOpponentEnv(AstroPartyTrainEnv):
    """Draws a new opponent from OPPONENTS at the start of every episode, with the
    probabilities in `mix` (changed between epochs through set_mix()). The name "pool"
    stands for a past snapshot of our own model, drawn uniformly from the pool."""

    def __init__(self, mix, **kwargs):
        self.set_mix(mix)
        self.pool = []
        self.opponent_rng = np.random.default_rng()
        super().__init__(**kwargs)

    def set_mix(self, mix):
        self.mix_names = list(mix)
        self.mix_probs = np.array([mix[n] for n in self.mix_names], dtype=float)
        self.mix_probs /= self.mix_probs.sum()

    def add_to_pool(self, path):
        self.pool.append(PolicyOpponent(path))

    def reset(self, *, seed=None, options=None):
        if seed is not None:
            self.opponent_rng = np.random.default_rng(seed)
        name = self.mix_names[self.opponent_rng.choice(len(self.mix_names), p=self.mix_probs)]
        if name == "pool":
            self.opponent_fn = self.pool[self.opponent_rng.integers(len(self.pool))]
        else:
            self.opponent_fn = OPPONENTS[name]
        return super().reset(seed=seed, options=options)


def make_env():
    # Monitor records episode return/length, shown as rollout/ep_rew_mean in the log
    return Monitor(MixedOpponentEnv(mix=my_config["stages"][0]["mix"], shaping=my_config["shaping"]))


EVAL_SEED_BASE = 5000


def evaluate(model, opponent_fn, eval_episode_num):
    """Roll out eval_episode_num duels against opponent_fn using
    AstroPartyEvalEnv's sparse "dead astronaut" reward -- i.e. the same
    signal eval_astro_party.py actually grades with -- so this number is meaningful
    progress tracking even though training itself uses train_astro_party_env.py's dense
    shaped reward. Returns (win rate, draw rate).
    Uses seeds from EVAL_SEED_BASE, away from the public test seeds 0-99: picking the
    best checkpoint on the test seeds themselves overstates how it does on new ones."""
    env = AstroPartyEvalEnv()
    wins, draws = 0, 0
    for seed in range(EVAL_SEED_BASE, EVAL_SEED_BASE + eval_episode_num):
        obs, _ = env.reset(seed=seed)
        done = False
        while not done:
            action, _ = model.predict(obs["ship1"], deterministic=True)
            opponent_action = opponent_fn(obs["ship2"])
            obs, rewards, terms, truncs, _ = env.step({
                "ship1": decode_action(action),
                "ship2": decode_action(opponent_action),
            })
            done = terms["ship1"] or truncs["ship1"]
        if env.ships["ship1"].alive and not env.ships["ship2"].alive:
            wins += 1
        elif env.ships["ship1"].alive and env.ships["ship2"].alive:
            draws += 1
    env.close()
    return wins / eval_episode_num, draws / eval_episode_num


def collect(vec_env, n_steps, model=None):
    """Play n_steps transitions (summed over all envs) and return the observations with
    sniper_bot's action for each as the label. Ship1 is flown by sniper_bot itself when
    model is None, otherwise by the model (deterministic)."""
    obs = vec_env.reset()
    all_obs, all_labels = [], []
    for _ in range(n_steps // vec_env.num_envs):
        labels = np.array(vec_env.env_method("expert_action"), dtype=np.float32)
        actions = labels if model is None else model.predict(obs, deterministic=True)[0]
        all_obs.append(obs)
        all_labels.append(labels)
        obs, _, _, _ = vec_env.step(actions)
    return np.concatenate(all_obs), np.concatenate(all_labels)


def bc_fit(model, obs, labels, bc):
    """Supervised step of behaviour cloning: regress the policy's mean action onto the labels."""
    policy = model.policy
    # Supervised training is much faster on the GPU, when there is one; PPO itself runs on the CPU
    device = "cuda" if th.cuda.is_available() else "cpu"
    policy.to(device)
    params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = th.optim.Adam(params, lr=bc["lr"])
    obs_t = th.as_tensor(obs, dtype=th.float32, device=device)
    labels_t = th.as_tensor(labels, dtype=th.float32, device=device)
    for epoch in range(bc["epochs"]):
        perm = th.randperm(len(obs_t))
        losses = []
        for i in range(0, len(obs_t), bc["batch_size"]):
            idx = perm[i:i + bc["batch_size"]].to(device)
            mean = policy.get_distribution(obs_t[idx]).distribution.mean
            loss = ((mean - labels_t[idx]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
    policy.to("cpu")
    print(f"   BC: {len(obs_t)} samples, final loss {np.mean(losses):.4f}")


def pretrain_bc(model, config):
    """Behaviour cloning with DAgger, see config["bc"]."""
    bc = config["bc"]
    vec_env = model.get_env()
    print("BC: collecting expert demonstrations")
    obs, labels = collect(vec_env, bc["expert_steps"])
    bc_fit(model, obs, labels, bc)
    for it in range(bc["dagger_iters"]):
        new_obs, new_labels = collect(vec_env, bc["dagger_steps"], model)
        obs, labels = np.concatenate([obs, new_obs]), np.concatenate([labels, new_labels])
        bc_fit(model, obs, labels, bc)
        rusher_win, _ = evaluate(model, rusher_bot_action, config["eval_episode_num"])
        sniper_win, _ = evaluate(model, sniper_bot_action, config["eval_episode_num"])
        print(f"BC DAgger round {it + 1}: vs rusher {rusher_win:.2f}, vs sniper {sniper_win:.2f}")
    with th.no_grad():
        model.policy.log_std.fill_(bc["log_std"])
    model.save(config["save_path"] + "_bc")


def set_actor_trainable(model, trainable):
    """Freeze or unfreeze the policy (actor) part of the network; the value part stays trainable."""
    policy = model.policy
    for module in (policy.mlp_extractor.policy_net, policy.action_net):
        for p in module.parameters():
            p.requires_grad = trainable
    policy.log_std.requires_grad = trainable


def evaluate_bots(model, config):
    """Win rates against the eval bots (see evaluate()), as a dict."""
    wins = {}
    if config["eval_passive"]:
        wins["passive"], _ = evaluate(model, passive_bot_action, config["eval_episode_num"])
    wins["rusher"], rusher_draw = evaluate(model, rusher_bot_action, config["eval_rusher_episodes"])
    wins["sniper"], sniper_draw = evaluate(model, sniper_bot_action, config["eval_episode_num"])
    if "passive" in wins:
        print(f"   - vs passive: win {wins['passive']:.2f}")
    print(f"   - vs rusher: win {wins['rusher']:.2f}, draw {rusher_draw:.2f}")
    print(f"   - vs sniper: win {wins['sniper']:.2f}, draw {sniper_draw:.2f}")
    return wins


def train(model, config):
    """Train agent using SB3 algorithm and my_config"""
    stage = config["start_stage"]
    # The starting point (epoch 0) is a checkpoint too: saved, evaluated, and the bar
    # every later checkpoint has to beat to become the best model
    model.save(config["save_path"] + "_ep0")
    print(f"\nEpoch 0 (before training), {config['eval_rusher_episodes']} duels vs rusher, "
          f"{config['eval_episode_num']} vs the others:")
    wins = evaluate_bots(model, config)
    current_best = wins["rusher"] if config["select_on"] == "rusher" else wins["rusher"] + wins["sniper"]
    model.save(config["save_path"])
    for path in config["self_play"]["pool_init"]:
        # Earlier models of ours that are not in the submission are left out, so the
        # run can be reproduced from the submitted files alone
        try:
            open(path, "rb").close()
        except FileNotFoundError:
            print(f"Self-play: {path} not found, left out of the opponent pool")
            continue
        model.get_env().env_method("add_to_pool", path)
    model.get_env().env_method("set_mix", config["stages"][stage]["mix"])
    start_time = time.time()

    for epoch in range(config["epoch_num"]):
        epoch_start_time = time.time()
        expert_coef = config["expert_coef_start"] * max(0.0, 1.0 - epoch / config["expert_anneal_epochs"])
        model.get_env().env_method("set_expert_coef", expert_coef)
        set_actor_trainable(model, epoch >= config["value_warmup_epochs"])

        model.learn(
            total_timesteps=config["timesteps_per_epoch"],
            reset_num_timesteps=False,
        )

        epoch_duration = time.time() - epoch_start_time
        total_duration = time.time() - start_time

        print(f"\n{'='*60}")
        print(f"Epoch {epoch + 1}/{config['epoch_num']} completed")
        print(f"{'='*60}")
        print(f"Training Speed:")
        print(f"   - Epoch time: {epoch_duration:.1f}s")
        print(f"   - Total time: {total_duration/60:.1f} min")
        print(f"Performance (sparse eval reward, {config['eval_rusher_episodes']} duels vs rusher, "
              f"{config['eval_episode_num']} vs the others):")
        print(f"   - curriculum stage: {stage} {config['stages'][stage]['mix']}, expert coef {expert_coef:.4f}")
        eval_start = time.time()
        wins = evaluate_bots(model, config)
        print(f"   - Eval time: {time.time() - eval_start:.1f}s")
        rusher_win, sniper_win = wins["rusher"], wins["sniper"]

        model.save(config["save_path"] + "_last")
        model.save(f"{config['save_path']}_ep{epoch + 1}")

        ### Self-play: add a frozen snapshot of the current model to the opponent pool
        if (epoch + 1) % config["self_play"]["add_every"] == 0:
            snapshot = f"{config['save_path']}_pool{epoch + 1}"
            model.save(snapshot)
            model.get_env().env_method("add_to_pool", snapshot + ".zip")
            print(f"Self-play: added {snapshot}.zip to the opponent pool")

        ### Curriculum: move on to the next opponent mix once this one is beaten
        current = config["stages"][stage]
        if current["promote_on"] is not None and wins[current["promote_on"]] >= current["promote_at"]:
            stage += 1
            model.get_env().env_method("set_mix", config["stages"][stage]["mix"])
            print(f"Curriculum: promoted to stage {stage} {config['stages'][stage]['mix']}")

        ### Save best model (see config["select_on"])
        score = rusher_win if config["select_on"] == "rusher" else rusher_win + sniper_win
        if current_best < score:
            print("Saving New Best Model")
            print(f"   - Previous best ({config['select_on']}): {current_best:.2f} -> {score:.2f}")
            current_best = score

            save_path = config["save_path"]
            model.save(save_path)
        print("-"*60)

    total_time = (time.time() - start_time)
    print(f"\n{'='*60}")
    print(f"Training Complete")
    print(f"{'='*60}")
    print(f"Total time: {total_time:.1f} seconds")


if __name__ == "__main__":
    # The env processes need the CPU cores; the small network trains fine on 2 threads
    th.set_num_threads(2)
    train_env = SubprocVecEnv([make_env for _ in range(my_config["num_train_envs"])])

    # Create model from loaded config and train
    # Note: Set verbose to 0 if you don't want info messages
    if my_config["init_model"] is not None:
        model = my_config["algorithm"].load(
            my_config["init_model"], env=train_env, device="cpu", tensorboard_log=my_config["run_id"],
        )
    else:
        model = my_config["algorithm"](
            my_config["policy_network"],
            train_env,
            verbose=1,
            tensorboard_log=my_config["run_id"],
            device="cpu",  # small MLP: the CPU is as fast as the GPU and leaves it free
            **my_config["algorithm_kwargs"],
        )
        if my_config["start"] == "ace":
            init_ace_head(model)
        elif my_config["start"] == "bc":
            pretrain_bc(model, my_config)
    train(model, my_config)
