"""Training environment: a single-agent gym.Env where you fly ship1.

ship2 is flown by `opponent_fn`: any callable that takes ship2's observation
(Box(84,), same layout as yours, from ship2's point of view) and returns a
Box(3,) action. Use a rule-based bot (models/sniper_bot.py) or a trained
model wrapped as
`lambda obs: model.predict(obs, deterministic=True)[0]`, including a frozen copy
of your own model for self-play. Reassign `env.opponent_fn` whenever you like.

THE REWARD IS YOURS TO DESIGN: everything is in the weights and the `reward()`
method below. Grading does not use it; it uses envs/eval_astro_party_env.py's sparse
+1/-1 for the final kill.

The game itself (physics, weapons, observation layout) lives in envs/game.py.
Each game step returns a list of Events (kill, eject, asteroid_hit, pickup,
respawn). `reward()` turns them into a number. For other shaping, read the
game state directly: self.game.ships["ship1"].pos, .vel, .angle, .ammo,
.mode, self.game.bullets, self.game.asteroids, ... (see envs/game.py).

Action: Box(3,) [turn_rate, thrust, shoot_signal] in [-1, 1]; shoot_signal > 0 fires.
"""
import numpy as np

import gymnasium as gym
from gymnasium import spaces

from envs.game import (ARENA_W, ASTRONAUT_RADIUS, BULLET_RADIUS, BULLET_SPEED, FPS, SHIP_RADIUS,
                       AstroPartyGame, decode_action, observation_space)
from envs.render import Renderer
from models.sniper_bot import RuleBot, intercept_time, line_of_sight

# The expert copied by behaviour cloning and used for expert-action shaping: the TAs'
# RuleBot with sniper_bot's settings. (Also tried: near=500, far=500, fire_tol=1.2,
# max_shot_time=0.6, found by a sweep against rusher_bot; it beat rusher_bot in 90% of
# 200 duels vs ~77% for sniper_bot's settings, but the cloned policy did no better.)
EXPERT_BOT = RuleBot(near=380.0, far=620.0, fire_tol=0.8)

# ----------------------------------------------------------------- reward weights
KILL_REWARD = 50.0          # you kill the enemy pilot (wins the duel); -50 if yours is killed
EJECT_REWARD = 15.0         # you destroy the enemy ship (its pilot ejects)
EJECTED_PENALTY = -15.0     # your ship is destroyed (tried -30: an ejected pilot almost never survived)
RESPAWN_REWARD = 5.0        # your ejected pilot survives long enough to get a new ship
ASTEROID_HIT_REWARD = 1.0   # your shot hits an asteroid
PICKUP_REWARD = 3.0         # you grab a laser pickup
APPROACH_COEF = 0.0         # reward per unit of distance you close to the enemy (negative if you back off);
                            # off: rushing in mostly got the agent shot
AIM_COEF = 0.01             # per step, times cos(angle between your nose and where a bullet would meet the enemy)
GOOD_SHOT_REWARD = 0.5      # you fire with a clear line of sight and the aim error within the target's size
BAD_SHOT_REWARD = -0.2      # you fire anywhere else (ammo is scarce: 3 rounds, 1 s per reload)
DANGER_PENALTY = -0.15      # per step, per enemy bullet on course to hit you within DANGER_HORIZON seconds
DANGER_HORIZON = 0.6
RANGE_BONUS = 0.0           # per step while both are ships and RANGE_MIN < distance < RANGE_MAX px
RANGE_MIN, RANGE_MAX = 300.0, 650.0  # (tried 0.01: rusher closes to 120-260 px and fires loosely,
                                     # so at range there is more time to dodge its shots)
STEP_PENALTY = -0.005       # every step
EXPERT_COEF = 0.0           # per step, times -(distance between your action and what EXPERT_BOT would do);
                            # set by the training script with set_expert_coef() and annealed to 0, so it
                            # only guides early learning: the final policy is trained on the game reward


class AstroPartyTrainEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": FPS}

    def __init__(self, opponent_fn=None, render_mode=None, random_spawn=True, shaping=True):
        # random_spawn=False starts every game from the same fixed spawn points, an
        # easier setting to begin with. Grading always uses random spawns.
        # shaping=False keeps only the game-event rewards (kill, eject, respawn, asteroid
        # hit, pickup, step penalty): for fine-tuning a policy that already plays well,
        # which the shaping terms written for learning from scratch would pull away from
        # what wins (e.g. BAD_SHOT_REWARD punishes the deliberate misses of a spread volley).
        self.shaping = shaping
        self.game = AstroPartyGame(random_spawn=random_spawn)
        self.renderer = Renderer(render_mode)
        self.render_mode = render_mode
        self.observation_space = observation_space()
        self.action_space = spaces.Box(-1.0, 1.0, (3,), dtype=np.float32)
        self.opponent_fn = opponent_fn if opponent_fn is not None else (lambda obs: np.zeros(3, dtype=np.float32))
        self.expert_coef = EXPERT_COEF

    def set_expert_coef(self, coef):
        self.expert_coef = coef

    def reset(self, *, seed=None, options=None):
        self.game.reset(seed)
        self.prev_dist = self.distance()
        self.prev_shots_left = self.shots_left()
        if self.render_mode == "human":
            self.render()
        return self.game.observe("ship1"), {}

    def step(self, action):
        opponent_action = self.opponent_fn(self.game.observe("ship2"))
        expert_gap = self.expert_gap(action) if self.expert_coef > 0 else 0.0
        events = self.game.step({"ship1": decode_action(action), "ship2": decode_action(opponent_action)})
        # The game turns the ship before it fires, so aim is judged after the step,
        # from the direction the shot actually left in
        aim_cos, aim_ok = self.aim() if self.shaping else (0.0, False)
        reward = self.reward(events, aim_cos, aim_ok) - self.expert_coef * expert_gap
        if self.render_mode == "human":
            self.render()
        return self.game.observe("ship1"), reward, self.game.done, self.game.truncated, {}

    # ----------------------------------------------------------------- reward

    def reward(self, events, aim_cos=0.0, aim_ok=False) -> float:
        """Your reward for one step, given what happened in it (`events`) and how well
        you were aiming when it started (`aim_cos`, `aim_ok`, see aim())."""
        me = "ship1"
        r = STEP_PENALTY
        for e in events:
            if e.kind == "kill":
                r += KILL_REWARD if e.by == me else -KILL_REWARD
            elif e.kind == "eject":
                r += EJECT_REWARD if e.by == me else EJECTED_PENALTY
            elif e.kind == "respawn" and e.by == me:
                r += RESPAWN_REWARD
            elif e.kind == "asteroid_hit" and e.by == me:
                r += ASTEROID_HIT_REWARD
            elif e.kind == "pickup" and e.by == me:
                r += PICKUP_REWARD
        if not self.shaping:
            return r

        # Shaping: get closer to the enemy.
        dist = self.distance()
        if not self.game.done:
            r += APPROACH_COEF * (self.prev_dist - dist)
        self.prev_dist = dist

        # Shaping: point the nose at the enemy, and only fire when the shot can hit.
        r += AIM_COEF * aim_cos
        shots_left = self.shots_left()
        if shots_left < self.prev_shots_left:  # fired a bullet or the laser this step
            r += GOOD_SHOT_REWARD if aim_ok else BAD_SHOT_REWARD
        self.prev_shots_left = shots_left

        # Shaping: don't sit in the path of an incoming bullet.
        r += DANGER_PENALTY * self.threats()

        # Shaping: duel from range rather than up close.
        ships = self.game.ships
        if ships["ship1"].mode == "ship" and ships["ship2"].mode == "ship" and ships["ship2"].alive:
            if RANGE_MIN < dist * (ARENA_W / 2) < RANGE_MAX:
                r += RANGE_BONUS
        return r

    def expert_action(self) -> np.ndarray:
        """What EXPERT_BOT would do as ship1 in the current state (labels for behaviour cloning),
        except that it fires whenever its aim is good, as if the gun were always loaded.
        Pressing fire while reloading or cooling down does nothing, so this plays the same,
        but "fire" goes from ~1% to ~14% of the labels, which a network can actually learn."""
        obs = self.game.observe("ship1")
        obs[8] = 1.0   # ammo_frac: full magazine
        obs[11] = 1.0  # ready: fire cooldown over
        return EXPERT_BOT(obs)

    def expert_gap(self, action) -> float:
        """How far `action` is from EXPERT_BOT's action in the current state:
        squared difference of turn and thrust (each clipped to [-1, 1]) plus 1 if
        they disagree on whether to fire. Between 0 and 9."""
        expert = EXPERT_BOT(self.game.observe("ship1"))
        a = np.clip(np.asarray(action, dtype=np.float32), -1.0, 1.0)
        gap = float(np.sum((a[:2] - expert[:2]) ** 2))
        return gap + float((a[2] > 0) != (expert[2] > 0))

    def threats(self) -> int:
        """Enemy bullets whose straight path passes within hitting distance of ship1
        (moving at its current velocity) in the next DANGER_HORIZON seconds."""
        me = self.game.ships["ship1"]
        if not me.alive:
            return 0
        hit_r = (SHIP_RADIUS if me.mode == "ship" else ASTRONAUT_RADIUS) + BULLET_RADIUS
        n = 0
        for b in self.game.bullets:
            if b.owner == "ship1":
                continue
            rel, rel_v = b.pos - me.pos, b.vel - me.vel
            v2 = float(np.dot(rel_v, rel_v))
            t = -float(np.dot(rel, rel_v)) / v2 if v2 > 1e-6 else -1.0
            if 0.0 <= t <= DANGER_HORIZON and np.hypot(*(rel + rel_v * t)) < hit_r:
                n += 1
        return n

    def distance(self) -> float:
        """Distance between the two ships, in units of half the arena width."""
        p1, p2 = self.game.ships["ship1"].pos, self.game.ships["ship2"].pos
        return float(np.hypot(*(p2 - p1))) / (ARENA_W / 2)

    def shots_left(self) -> int:
        """Bullets in the magazine plus laser charges; it drops exactly when ship1 fires."""
        ship = self.game.ships["ship1"]
        return ship.ammo + ship.laser_charges

    def aim(self):
        """How well ship1's nose points at where a bullet fired now would meet ship2.
        Returns (cos of the aim error, whether a shot in that direction is on target
        with a clear line of sight). (0, False) while ship1 is ejected or ship2 is dead."""
        me, opp = self.game.ships["ship1"], self.game.ships["ship2"]
        if me.mode != "ship" or not opp.alive:
            return 0.0, False
        rel = opp.pos - me.pos
        dist = float(np.hypot(*rel))
        # lead the target: where it will be when a bullet fired now reaches it
        t = intercept_time(rel[0], rel[1], opp.vel[0], opp.vel[1], BULLET_SPEED) or dist / BULLET_SPEED
        target = rel + opp.vel * t
        heading = np.array([np.sin(me.angle), -np.cos(me.angle)])  # also the direction shots leave in
        cos_err = float(np.dot(heading, target) / max(np.hypot(*target), 1e-6))
        target_r = ASTRONAUT_RADIUS if opp.mode == "astronaut" else SHIP_RADIUS
        on_target = cos_err > np.cos(np.arctan2(target_r, max(dist, 1.0)))
        if not on_target:  # skip the (slow) line-of-sight test, it can only matter when on target
            return cos_err, False
        asteroids = [(a.pos[0], a.pos[1], a.radius) for a in self.game.asteroids]
        clear = line_of_sight(me.pos[0], me.pos[1], me.pos[0] + target[0], me.pos[1] + target[1], asteroids)
        return cos_err, bool(clear)

    # ----------------------------------------------------------------- render

    def render(self):
        return self.renderer.draw(self.game)

    def close(self):
        self.renderer.close()
