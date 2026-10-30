"""Ace: hand-written tactical controller for Astro Party (obs(84,) -> action(3,)).

Duel: lead-aimed shots fired in a small spread (so a short-horizon dodger can't
slip all of them), range keeping, and dodging that simulates candidate
manoeuvres over the whole remaining flight time of every incoming bullet.
Hunt (enemy pilot ejected): ram / shoot it. Flee (we are ejected): hide behind
the planet and dodge bullets and the hunter.
"""
import math

import numpy as np

HW, HH = 600.0, 400.0
DT = 1.0 / 50
ARENA_W, ARENA_H = 1200.0, 800.0
SHIP_R, ASTRO_R, BULLET_R = 16.0, 9.0, 4.0
MAX_SPEED, THRUST, REV = 260.0, 700.0, 0.5
TS = 3.5 * DT                      # rad per step at full turn
DRAG = 0.999
ASTRO_MAX, ASTRO_ACC, ASTRO_DRAG = 110.0, 380.0, 0.995
BULLET_SPEED = 620.0
PX, PY, PLANET_R = 600.0, 400.0, 100.0
NOSE = 20.0


def _build_walls():
    centers = [(140, 130), (140, 670), (1060, 130), (1060, 670), (600, 40), (600, 760)]
    hw, hh, t = 50.0, 33.0, 5.0
    walls = []
    for cx, cy in centers:
        walls += [(cx, cy - hh, hw, t), (cx, cy + hh, hw, t), (cx - hw, cy, t, hh),
                  (cx + hw, cy, t, hh), (cx, cy, hw, t), (cx, cy, t, hh)]
    return np.array(walls, dtype=np.float64)


WALLS = _build_walls()


def wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def intercept_time(dx, dy, vx, vy, speed):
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
    dx, dy = bx - ax, by - ay
    L2 = dx * dx + dy * dy
    if L2 < 1e-9:
        return math.hypot(ax - cx, ay - cy) < r
    t = min(max(((cx - ax) * dx + (cy - ay) * dy) / L2, 0.0), 1.0)
    return math.hypot(ax + t * dx - cx, ay + t * dy - cy) < r


def seg_walls_blocked(ax, ay, bx, by, pad):
    """Does segment a->b cross any cover bar (expanded by pad)? Vectorised slab test."""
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
    if seg_circle_blocked(ax, ay, bx, by, PX, PY, PLANET_R + pad):
        return False
    if seg_walls_blocked(ax, ay, bx, by, pad):
        return False
    for cx, cy, r in asteroids:
        if seg_circle_blocked(ax, ay, bx, by, cx, cy, r + pad):
            return False
    return True


def ray_block_time(x, y, vx, vy):
    """Seconds until a bullet at (x, y) moving (vx, vy) hits the planet, a cover bar or
    leaves the arena (asteroids ignored: they move)."""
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
    def __init__(self, o):
        o = np.asarray(o, dtype=np.float64)
        self.px, self.py = o[0] * HW + HW, o[1] * HH + HH
        self.vx, self.vy = o[2] * MAX_SPEED, o[3] * MAX_SPEED
        self.ang = math.atan2(o[5], o[4])
        self.ammo = int(round(o[8] * 3))
        self.laser = o[10] > 0.5
        self.ready = o[11] > 0.5
        self.astro = o[12] > 0.5
        self.respawn = o[13]
        self.ox, self.oy = self.px + o[14] * HW, self.py + o[15] * HH
        self.ovx, self.ovy = self.vx + o[16] * MAX_SPEED, self.vy + o[17] * MAX_SPEED
        self.oang = self.ang + math.atan2(o[19], o[18])
        self.opp_alive = o[20] > 0.5
        self.opp_astro = o[21] > 0.5
        self.opp_ammo = int(round(o[22] * 3))
        self.opp_laser = o[24] > 0.5
        self.opp_ready = o[25] > 0.5
        self.asteroids = [(self.px + o[26 + 3 * k] * HW, self.py + o[27 + 3 * k] * HH, o[28 + 3 * k] * HW)
                          for k in range(4)]
        self.pickups = [(self.px + o[38 + 3 * j] * HW, self.py + o[39 + 3 * j] * HH)
                        for j in range(2) if o[40 + 3 * j] > 0.5]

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


# Stand-off bands (near, far) of the TA bots' two styles: rusher, sniper. Used only to
# predict where an opponent that flies like them will be when our bullet arrives.
BOT_STYLES = ((120.0, 260.0), (380.0, 620.0))


def predict_path(s, near, far, K):
    """Opponent positions for the next K ticks if it flies like a RuleBot with this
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


TURNS = np.array([-1.0, -0.5, 0.0, 0.5, 1.0])
THRUSTS = np.array([1.0, 0.5, 0.0, -1.0])
CAND = np.array([(t, th) for t in TURNS for th in THRUSTS])


class Ace:
    def __init__(self, d_min=480.0, d_max=650.0, aim_lat=9.0, spread=24.0, t_max=1.8,
                 threat_t=1.6, threat_miss=70.0, safe_gap=10.0, w_turn=4.0, w_thr=2.0,
                 hunt_aim_lat=5.0, hunt_spread=12.0, orbit_gap=14.0, orbit_lead=0.55,
                 predict=True, closing_speed=60.0, merge_px=14.0, cover_px=18.0, both_styles=False, cv_vs_holders=False,
                 w_range=0.0, range_floor=420.0, dodge_keep_aim=False, refire=False, flank_min_dist=None):
        self.d_min, self.d_max = d_min, d_max
        self.aim_lat, self.spread, self.t_max = aim_lat, spread, t_max
        self.threat_t, self.threat_miss, self.safe_gap = threat_t, threat_miss, safe_gap
        self.w_turn, self.w_thr = w_turn, w_thr
        self.hunt_aim_lat, self.hunt_spread = hunt_aim_lat, hunt_spread
        self.orbit_gap, self.orbit_lead = orbit_gap, orbit_lead
        self.predict, self.closing_speed = predict, closing_speed
        self.merge_px, self.cover_px = merge_px, cover_px
        self.both_styles = both_styles
        self.mode, self.dodging = "", False
        self.cv_vs_holders = cv_vs_holders
        self.w_range, self.range_floor = w_range, range_floor
        self.dodge_keep_aim, self.refire, self.flank_min_dist = dodge_keep_aim, refire, flank_min_dist
        self.aim_point = None

    # ------------------------------------------------------------ main
    def __call__(self, obs):
        s = State(obs)
        self.aim_point = None
        if not s.opp_alive:
            return np.array([0.0, 0.0, -1.0], dtype=np.float32)
        if s.astro:
            turn, thrust, fire = self.flee(s)
        elif s.opp_astro:
            turn, thrust, fire = self.hunt(s)
        else:
            turn, thrust, fire = self.duel(s)
        self.mode = "astro" if s.astro else ("hunt" if s.opp_astro else self.mode)
        t0, th0 = turn, thrust
        turn, thrust = self.dodge(s, turn, thrust)
        self.dodging = (turn, thrust) != (t0, th0)
        if self.refire and turn != t0 and self.mode not in ("astro", "hunt") and not s.laser:
            fire = False
            if self.aim_point is not None and s.ready and s.ammo > 0 and len(s.my_bullets) < 4:
                gx, gy = self.aim_point
                hx, hy = math.sin(s.ang), -math.cos(s.ang)
                nx, ny = s.px + NOSE * hx, s.py + NOSE * hy
                after = wrap(math.atan2(gx - nx, -(gy - ny)) - (s.ang + turn * TS))
                if abs(after) < math.atan2(self.aim_lat, max(math.hypot(gx - nx, gy - ny), 1.0)):
                    hx2, hy2 = math.sin(s.ang + turn * TS), -math.cos(s.ang + turn * TS)
                    fire = line_clear(s.px + NOSE * hx2, s.py + NOSE * hy2, gx, gy, s.asteroids)
        return np.array([turn, thrust, 1.0 if fire else -1.0], dtype=np.float32)

    # ------------------------------------------------------------ aiming
    def aim(self, s, tx, ty, tvx, tvy, lateral=0.0):
        """Turn command and post-turn heading error to hit (tx, ty) moving (tvx, tvy),
        offset sideways by `lateral` px at the intercept. Returns (turn, err_after, t, dist)."""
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

    def volley_offset(self, s, tx, ty, tvx, tvy, spread=None):
        """Lateral offset (px at the target) for the next shot: one at the lead point,
        then one each side, judged from where our bullets already in flight will pass."""
        spread = self.spread if spread is None else spread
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
        tx, ty, tvx, tvy = s.ox, s.oy, s.ovx, s.ovy
        fire = False
        if s.laser:
            # laser is instant: aim straight at the target
            dx, dy = tx - s.px, ty - s.py
            err = wrap(math.atan2(dx, -dy) - s.ang)
            turn = max(-1.0, min(1.0, err / TS))
            after = err - turn * TS
            hx, hy = math.sin(s.ang + turn * TS), -math.cos(s.ang + turn * TS)
            clear = line_clear(s.px + NOSE * hx, s.py + NOSE * hy, tx, ty, s.asteroids, pad=0.0)
            fire = s.ready and clear and abs(after) < math.atan2(10.0, max(s.dist, 1.0))
        elif self.predict:
            turn, fire = self.duel_shot(s)
        else:
            off = self.volley_offset(s, tx, ty, tvx, tvy)
            turn, after, t, d, (ix, iy) = self.aim(s, tx, ty, tvx, tvy, off or 0.0)
            tol = math.atan2(self.aim_lat, max(d, 1.0))
            if off is not None and s.ready and s.ammo > 0 and len(s.my_bullets) < 4 and abs(after) < tol \
                    and t < self.t_max:
                hx, hy = math.sin(s.ang + turn * TS), -math.cos(s.ang + turn * TS)
                fire = line_clear(s.px + NOSE * hx, s.py + NOSE * hy, ix, iy, s.asteroids)
        # range keeping: thrust along the nose, which points at the target
        dist = s.dist
        speed = math.hypot(s.vx, s.vy)
        heading_err = abs(wrap(math.atan2(tx - s.px, -(ty - s.py)) - s.ang))
        self.mode = "range"
        if not line_clear(s.px, s.py, tx, ty, [], pad=0.0) and (self.flank_min_dist is None or dist >= self.flank_min_dist):
            self.mode = "flank"
            # planet / cover in the way: orbit the planet towards the target
            fx, fy = self.flank_point(s)
            ferr = wrap(math.atan2(fx - s.px, -(fy - s.py)) - s.ang)
            turn = max(-1.0, min(1.0, ferr / TS))
            thrust = 1.0 if abs(ferr) < 0.6 else (0.3 if speed < 120 else 0.0)
            return turn, thrust, False
        if not line_clear(s.px, s.py, tx, ty, [], pad=0.0):
            fire = False
        if dist > self.d_max:
            thrust = 1.0 if heading_err < 0.6 else 0.2
        elif dist < self.d_min:
            thrust = -1.0 if heading_err < 1.2 else 0.0
        else:
            thrust = -0.6 if speed > 140 else 0.1
        return turn, thrust, fire

    def duel_shot(self, s):
        """Aim at where the opponent will be, under each guess of how it flies (like rusher,
        like sniper, constant velocity, then either side of the likeliest), firing the next
        shot at the first guess no bullet of ours in flight already covers."""
        K = int(self.t_max / DT)
        cv = np.stack([s.ox + s.ovx * DT * np.arange(1, K + 1), s.oy + s.ovy * DT * np.arange(1, K + 1)], axis=1)
        paths = {style: predict_path(s, *style, K) for style in BOT_STYLES}
        rx, ry = s.ox - s.px, s.oy - s.py
        radial = ((s.ovx - s.vx) * rx + (s.ovy - s.vy) * ry) / max(s.dist, 1.0)
        rusher_like = s.dist < BOT_STYLES[1][1] and radial < -self.closing_speed
        order = [BOT_STYLES[0], BOT_STYLES[1]] if rusher_like else [BOT_STYLES[1], BOT_STYLES[0]]
        if rusher_like or not self.cv_vs_holders:
            guesses = [paths[order[0]]] + ([paths[order[1]]] if self.both_styles else []) + [cv]
        else:
            # an opponent holding its range: constant velocity predicts it about as well
            guesses = [cv, paths[order[0]]]
        # bullets already flying: positions over the same ticks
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
        # spread either side of the likeliest guess, right after it
        (px0, py0), k0, p0 = targets[0]
        ax, ay = px0 - nx, py0 - ny
        L = math.hypot(ax, ay) or 1.0
        sides = []
        for side in (1.0, -1.0):
            shifted = p0 + np.array([-ay / L, ax / L]) * side * self.spread
            sides.append(((px0 - ay / L * side * self.spread, py0 + ax / L * side * self.spread), k0, shifted))
        targets = targets[:1] + sides + targets[1:]
        chosen, used = None, []
        for (gx, gy), kk, path in targets:
            if any(math.hypot(gx - ux, gy - uy) < self.merge_px for ux, uy in used):
                continue
            used.append((gx, gy))
            covered = any(np.min(np.hypot(f[:, 0] - path[:, 0], f[:, 1] - path[:, 1])) < self.cover_px
                          for f in flying)
            if not covered:
                chosen = (gx, gy, kk)
                break
        if chosen is None:
            (gx, gy), kk, _ = targets[0]
            err = wrap(math.atan2(gx - nx, -(gy - ny)) - s.ang)
            return max(-1.0, min(1.0, err / TS)), False
        gx, gy, kk = chosen
        self.aim_point = (gx, gy)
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
        sx, sy = s.px - PX, s.py - PY
        ox, oy = s.ox - PX, s.oy - PY
        th_s, th_o = math.atan2(sy, sx), math.atan2(oy, ox)
        direction = 1.0 if wrap(th_o - th_s) > 0 else -1.0
        r = min(max(math.hypot(sx, sy), PLANET_R + 110), 330.0)
        th = th_s + direction * 0.7
        return PX + r * math.cos(th), PY + r * math.sin(th)

    def hunt(self, s):
        tx, ty, tvx, tvy = s.ox, s.oy, s.ovx, s.ovy
        fire = False
        turn_a = None
        if s.ready and (s.ammo > 0 or s.laser) and len(s.my_bullets) < 4:
            off = self.volley_offset(s, tx, ty, tvx, tvy, spread=self.hunt_spread)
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
        # hide point: far side of the planet from the opponent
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
        """Incoming objects that could hit us: (x, y, vx, vy, hit_radius, life_s)."""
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
        threats = self.threats(s)
        if not threats:
            return pref_turn, pref_thrust
        horizon_s = min(max(min(t[5], self.threat_t) for t in threats) + 0.1, self.threat_t + 0.1)
        H = max(4, int(horizon_s / DT))
        if self.dodge_keep_aim:
            keep = np.array([(pref_turn, f) for f in THRUSTS])
            cand = np.vstack([CAND, keep, [[pref_turn, pref_thrust]]])
        else:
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
            # safety first; among safe manoeuvres keep close to the plan and out of close range
            cost = pref_pen.copy()
            if s.opp_alive and not s.opp_astro and not s.astro and self.w_range > 0:
                ex = min(max(s.ox + s.ovx * H * DT, SHIP_R), ARENA_W - SHIP_R)
                ey = min(max(s.oy + s.ovy * H * DT, SHIP_R), ARENA_H - SHIP_R)
                d_end = np.hypot(P[-1, :, 0] - ex, P[-1, :, 1] - ey)
                cost += self.w_range * np.maximum(0.0, self.range_floor - d_end) / 100.0
            cost[~safe] = np.inf
            best = int(np.argmin(cost))
        else:
            best = int(np.argmax(clearance - pref_pen))
        return float(cand[best, 0]), float(cand[best, 1])
