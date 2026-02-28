import argparse
import math
import random
from pathlib import Path

import arcade

try:
    import torch
except ImportError:
    torch = None

SCREEN_W = 640
SCREEN_H = 640
TITLE = "1v1 Arcade: Александр vs Bot"
ARENA_CX = SCREEN_W / 2
ARENA_CY = SCREEN_H / 2
ARENA_R = 280.0

START_RADIUS = 20.0
MIN_RADIUS = 10.0
MAX_RADIUS = ARENA_R - 5.0
BOOST_MULTIPLIER = 2.5
BOOST_RADIUS_COST_PER_SEC = 12.0
BASE_FOOD_GAIN = 4.0
FOOD_MARGIN = 20.0
FOOD_COUNT = 2
PVP_BASE_LOSS_PER_SEC = 10.0
PVP_GAIN_RATIO = 0.35
PVP_DIFF_LOSS_MULTIPLIER = 0.8
PVP_MAX_DIFF_FACTOR = 2.5
FOOD_PRIORITY_DISTANCE = 95.0
CRITICAL_THREAT_DISTANCE = 70.0

SIM_DT = 1.0 / 120.0
SIM_SPEED_VISIBLE = 1.0
SIM_SPEED_HIDDEN = 10.0
MAX_STEPS_PER_FRAME = 600
ROUND_TIME_LIMIT = 30.0

PPO_HORIZON = 512
PPO_EPOCHS = 4
PPO_MINIBATCH_SIZE = 128
PPO_CLIP = 0.2
PPO_GAMMA = 0.99
PPO_LAMBDA = 0.95
PPO_LR = 1e-4
PPO_VALUE_COEF = 0.5
PPO_ENTROPY_COEF = 0.01
PPO_MAX_GRAD_NORM = 0.5
LOGIT_CLAMP = 20.0
LOGP_DIFF_CLAMP = 20.0
POLICY_HIDDEN = 32

SURVIVAL_REWARD = 0.0005
IDLE_PENALTY = 0.003
FOOD_EAT_BONUS = 0.35
FOOD_PROGRESS_REWARD_COEF = 0.08
TERMINAL_WIN_REWARD = 0.6
TERMINAL_LOSS_PENALTY = 1.4
TERMINAL_DRAW_PENALTY = 0.4
ALEX_ELIMINATION_BONUS = 0.8
THREAT_PENALTY = 0.025

# Отдельные чекпойнты для 1v1, чтобы не пересекаться с другими режимами.
CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints_1v1"
CHECKPOINT_PATH = CHECKPOINT_DIR / "P1_1v1.pt"

FEATURE_KEYS = [
    "self_radius", "enemy_radius", "radius_ratio", "self_speed", "enemy_speed",
    "self_pos_x", "self_pos_y", "enemy_pos_x", "enemy_pos_y", "dist_to_enemy",
    "dist_to_food", "food_value", "dist_to_wall", "is_near_wall", "self_heading_x",
    "self_heading_y", "angle_food_alignment", "can_eat_enemy_now", "can_be_eaten_now",
    "enemy_dir_x", "enemy_dir_y", "food_dir_x", "food_dir_y", "time_since_last_food",
    "round_time", "round_time_left",
]

FOOD_VARIANTS = (
    {"chance": 0.6, "radius": 10.0, "value": 1.0, "color": arcade.color.GREEN},
    {"chance": 0.3, "radius": 10.0, "value": 1.5, "color": arcade.color.YELLOW},
    {"chance": 0.1, "radius": 10.0, "value": 2.0, "color": arcade.color.RED},
)


def set_seed(seed):
    if seed is None:
        return
    random.seed(seed)
    if torch is not None:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)


class TinyPolicyNet(torch.nn.Module):
    # Маленькая actor-critic сеть: policy logits + value.
    def __init__(self, in_dim, hidden=POLICY_HIDDEN, out_dim=7):
        super().__init__()
        self.body = torch.nn.Sequential(
            torch.nn.Linear(in_dim, hidden), torch.nn.Tanh(),
            torch.nn.Linear(hidden, hidden), torch.nn.Tanh(),
        )
        self.policy_head = torch.nn.Linear(hidden, out_dim)
        self.value_head = torch.nn.Linear(hidden, 1)

    def forward(self, x):
        h = self.body(x)
        return self.policy_head(h), self.value_head(h).squeeze(-1)


class Env1v1:
    # Логика мира 1v1 (без arcade-зависимостей на уровне физики/правил).
    def __init__(self):
        self.episode_count = 0
        self.total_steps = 0
        self.p1_wins = 0
        self.p2_wins = 0
        self.draws = 0
        self.last_winner = "none"
        self.reset()

    def _spawn_food(self):
        # Спаун еды внутри арены с дискретной "вкусностью".
        angle = random.uniform(0.0, 2.0 * math.pi)
        dist = (random.random() ** 0.5) * max(0.0, ARENA_R - FOOD_MARGIN)
        x = ARENA_CX + dist * math.cos(angle)
        y = ARENA_CY + dist * math.sin(angle)
        r = random.random()
        acc = 0.0
        for v in FOOD_VARIANTS:
            acc += v["chance"]
            if r <= acc:
                return {"x": x, "y": y, "radius": v["radius"], "value": v["value"], "color": v["color"]}
        v = FOOD_VARIANTS[-1]
        return {"x": x, "y": y, "radius": v["radius"], "value": v["value"], "color": v["color"]}

    def reset(self):
        self.episode_count += 1
        self.round_elapsed = 0.0
        self.needs_reset = False
        self.time_since_food_p1 = 0.0
        self.time_since_food_p2 = 0.0
        self.foods = [self._spawn_food() for _ in range(FOOD_COUNT)]
        self.p1 = {"id": "P1", "x": ARENA_CX - 90, "y": ARENA_CY, "vx": 0.0, "vy": 0.0, "radius": START_RADIUS, "alive": True, "color": arcade.color.BLUE}
        self.p2 = {"id": "P2", "x": ARENA_CX + 90, "y": ARENA_CY, "vx": 0.0, "vy": 0.0, "radius": START_RADIUS, "alive": True, "color": arcade.color.RED}
        self._update_features()

    def _current_speed(self, p):
        return max(180.0, 640.0 * (START_RADIUS / max(p["radius"], 1e-3)))

    def _nearest_food(self, p):
        best, bd = self.foods[0], 1e18
        for f in self.foods:
            dx = f["x"] - p["x"]
            dy = f["y"] - p["y"]
            d = dx * dx + dy * dy
            if d < bd:
                bd = d
                best = f
        return best

    def _apply_action(self, p, a, dt):
        if not p["alive"]:
            p["vx"] = p["vy"] = 0.0
            return
        sx = float(a.get("right", False)) - float(a.get("left", False))
        sy = float(a.get("up", False)) - float(a.get("down", False))
        if sx == 0.0 and sy == 0.0:
            p["vx"] = p["vy"] = 0.0
        else:
            speed = self._current_speed(p)
            if a.get("boost", False) and p["radius"] > MIN_RADIUS:
                speed *= BOOST_MULTIPLIER
            if sx != 0.0 and sy != 0.0:
                sx *= 0.70710678
                sy *= 0.70710678
            p["vx"] = sx * speed
            p["vy"] = sy * speed
        if a.get("boost", False) and p["radius"] > MIN_RADIUS and (p["vx"] != 0.0 or p["vy"] != 0.0):
            p["radius"] = max(MIN_RADIUS, p["radius"] - BOOST_RADIUS_COST_PER_SEC * dt)
        p["x"] += p["vx"] * dt
        p["y"] += p["vy"] * dt
        dx = p["x"] - ARENA_CX
        dy = p["y"] - ARENA_CY
        max_dist = max(0.0, ARENA_R - p["radius"])
        d2 = dx * dx + dy * dy
        if d2 > max_dist * max_dist and d2 > 0.0:
            d = math.sqrt(d2)
            k = max_dist / d
            p["x"] = ARENA_CX + dx * k
            p["y"] = ARENA_CY + dy * k

    def _eat_food(self, p):
        if not p["alive"]:
            return False
        for i, f in enumerate(self.foods):
            dx = p["x"] - f["x"]
            dy = p["y"] - f["y"]
            r = p["radius"] + f["radius"]
            if dx * dx + dy * dy <= r * r:
                p["radius"] = min(MAX_RADIUS, p["radius"] + BASE_FOOD_GAIN * f["value"])
                self.foods[i] = self._spawn_food()
                return True
        return False

    def _resolve_pvp(self, dt):
        a, b = self.p1, self.p2
        if not a["alive"] or not b["alive"]:
            return
        dx = a["x"] - b["x"]
        dy = a["y"] - b["y"]
        if dx * dx + dy * dy > (a["radius"] + b["radius"]) ** 2:
            return
        if a["radius"] > b["radius"]:
            w, l = a, b
        elif b["radius"] > a["radius"]:
            w, l = b, a
        else:
            w, l = (a, b) if (a["vx"] * a["vx"] + a["vy"] * a["vy"]) >= (b["vx"] * b["vx"] + b["vy"] * b["vy"]) else (b, a)
        diff = (w["radius"] - l["radius"]) / max(l["radius"], START_RADIUS)
        loss = PVP_BASE_LOSS_PER_SEC * (1.0 + PVP_DIFF_LOSS_MULTIPLIER * min(PVP_MAX_DIFF_FACTOR, max(0.0, diff))) * dt
        l["radius"] -= loss
        w["radius"] = min(MAX_RADIUS, w["radius"] + loss * PVP_GAIN_RATIO)
        if l["radius"] <= MIN_RADIUS:
            l["alive"] = False
            l["radius"] = 0.0
            l["vx"] = l["vy"] = 0.0

    def _features(self, me, enemy, tsf):
        food = self._nearest_food(me)
        dx_e, dy_e = enemy["x"] - me["x"], enemy["y"] - me["y"]
        de = math.sqrt(dx_e * dx_e + dy_e * dy_e)
        dx_f, dy_f = food["x"] - me["x"], food["y"] - me["y"]
        df = math.sqrt(dx_f * dx_f + dy_f * dy_f)
        max_dist = ARENA_R * 2.0
        dx_c, dy_c = me["x"] - ARENA_CX, me["y"] - ARENA_CY
        dist_wall = max(0.0, ARENA_R - me["radius"] - math.sqrt(dx_c * dx_c + dy_c * dy_c))
        ms = math.sqrt(me["vx"] * me["vx"] + me["vy"] * me["vy"])
        hx, hy = (0.0, 0.0) if ms <= 1e-9 else (me["vx"] / ms, me["vy"] / ms)
        fx, fy = (0.0, 0.0) if df <= 1e-9 else (dx_f / df, dy_f / df)
        t = min(self.round_elapsed / max(ROUND_TIME_LIMIT, 1e-6), 1.0)
        return {
            "self_radius": me["radius"] / MAX_RADIUS,
            "enemy_radius": enemy["radius"] / MAX_RADIUS,
            "radius_ratio": me["radius"] / max(enemy["radius"], 1e-6),
            "self_speed": self._current_speed(me) / 640.0,
            "enemy_speed": self._current_speed(enemy) / 640.0,
            "self_pos_x": (me["x"] - ARENA_CX) / ARENA_R,
            "self_pos_y": (me["y"] - ARENA_CY) / ARENA_R,
            "enemy_pos_x": (enemy["x"] - ARENA_CX) / ARENA_R,
            "enemy_pos_y": (enemy["y"] - ARENA_CY) / ARENA_R,
            "dist_to_enemy": de / max_dist,
            "dist_to_food": df / max_dist,
            "food_value": food["value"] / 2.0,
            "dist_to_wall": dist_wall / ARENA_R,
            "is_near_wall": float(dist_wall < 20.0),
            "self_heading_x": hx, "self_heading_y": hy, "angle_food_alignment": hx * fx + hy * fy,
            "can_eat_enemy_now": float(me["alive"] and enemy["alive"] and me["radius"] > enemy["radius"] and de <= (me["radius"] + enemy["radius"])),
            "can_be_eaten_now": float(me["alive"] and enemy["alive"] and enemy["radius"] > me["radius"] and de <= (me["radius"] + enemy["radius"])),
            "enemy_dir_x": dx_e / max_dist, "enemy_dir_y": dy_e / max_dist,
            "food_dir_x": dx_f / max_dist, "food_dir_y": dy_f / max_dist,
            "time_since_last_food": min(tsf / max(ROUND_TIME_LIMIT, 1e-6), 1.0),
            "round_time": t, "round_time_left": 1.0 - t,
        }

    def _update_features(self):
        self.nn_features_p1 = self._features(self.p1, self.p2, self.time_since_food_p1)
        self.nn_features_p2 = self._features(self.p2, self.p1, self.time_since_food_p2)

    def step(self, a1, a2, dt):
        # Один шаг среды. При done выставляет needs_reset, reset делает контроллер.
        if self.needs_reset:
            return {"done": True, "winner": self.last_winner}
        self.total_steps += 1
        self.round_elapsed += dt
        self.time_since_food_p1 += dt
        self.time_since_food_p2 += dt
        if self.round_elapsed >= ROUND_TIME_LIMIT:
            if abs(self.p1["radius"] - self.p2["radius"]) < 1e-6:
                self.draws += 1
                self.last_winner = "draw"
            elif self.p1["radius"] > self.p2["radius"]:
                self.p1_wins += 1
                self.last_winner = "P1"
            else:
                self.p2_wins += 1
                self.last_winner = "P2"
            self.needs_reset = True
            self._update_features()
            return {"done": True, "winner": self.last_winner}
        self._apply_action(self.p1, a1, dt)
        self._apply_action(self.p2, a2, dt)
        self._resolve_pvp(dt)
        if self._eat_food(self.p1):
            self.time_since_food_p1 = 0.0
        if self._eat_food(self.p2):
            self.time_since_food_p2 = 0.0
        done = (not self.p1["alive"]) or (not self.p2["alive"])
        if done:
            if self.p1["alive"] and not self.p2["alive"]:
                self.p1_wins += 1
                self.last_winner = "P1"
            elif self.p2["alive"] and not self.p1["alive"]:
                self.p2_wins += 1
                self.last_winner = "P2"
            else:
                self.draws += 1
                self.last_winner = "draw"
            self.needs_reset = True
        self._update_features()
        return {"done": done, "winner": self.last_winner if done else None}


class Game1v1(arcade.Window):
    # Оконный режим: рендер + тот же PPO-контур, что и в headless.
    def __init__(self):
        if torch is None:
            raise RuntimeError("torch is required")
        super().__init__(SCREEN_W, SCREEN_H, TITLE)
        arcade.set_background_color(arcade.color.GRAY)
        self.env = Env1v1()
        self.sim_acc = 0.0
        self.render_enabled = True
        self.speed_hidden = SIM_SPEED_HIDDEN
        self.speed_visible = SIM_SPEED_VISIBLE
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model = TinyPolicyNet(in_dim=len(FEATURE_KEYS)).to(self.device)
        self.model.eval()
        self.optim = torch.optim.Adam(self.model.parameters(), lr=PPO_LR)
        self.rollout = []
        self.loss = 0.0
        self.avg_reward = 0.0
        self.steps_per_second = 0.0
        self._load_checkpoint()
        self.hud = arcade.Text("", 16, SCREEN_H - 28, arcade.color.WHITE, 14)
        self.hud_off_1 = arcade.Text("", 16, SCREEN_H - 28, arcade.color.WHITE, 14)
        self.hud_off_2 = arcade.Text("", 16, SCREEN_H - 50, arcade.color.WHITE, 14)
        self.hud_off_3 = arcade.Text("", 16, SCREEN_H - 72, arcade.color.WHITE, 14)
        self.hud_off_4 = arcade.Text("", 16, SCREEN_H - 94, arcade.color.WHITE, 14)

    def _heuristic_bot_action(self):
        # Поведение бота как в основном проекте: риск/еда/преследование.
        me, enemy = self.env.p2, self.env.p1
        food = self.env._nearest_food(me)
        dx_food, dy_food = food["x"] - me["x"], food["y"] - me["y"]
        dx_enemy, dy_enemy = enemy["x"] - me["x"], enemy["y"] - me["y"]
        chase = me["radius"] > enemy["radius"] * 1.1
        run = enemy["radius"] > me["radius"] * 1.15
        food_dist_sq = dx_food * dx_food + dy_food * dy_food
        enemy_dist_sq = dx_enemy * dx_enemy + dy_enemy * dy_enemy
        food_is_near = food_dist_sq <= FOOD_PRIORITY_DISTANCE * FOOD_PRIORITY_DISTANCE
        critical_threat = run and (enemy_dist_sq <= CRITICAL_THREAT_DISTANCE * CRITICAL_THREAT_DISTANCE)
        if food_is_near and not critical_threat:
            tx, ty = dx_food, dy_food
        elif chase:
            tx, ty = dx_enemy, dy_enemy
        elif run:
            tx, ty = -dx_enemy, -dy_enemy
        else:
            tx, ty = dx_food, dy_food
        return {
            "left": tx < -4.0,
            "right": tx > 4.0,
            "down": ty < -4.0,
            "up": ty > 4.0,
            "boost": (chase and enemy_dist_sq > 80 * 80) or (run and enemy_dist_sq < 180 * 180),
        }

    def _policy_action(self):
        # Сэмплирование действия Александра из policy.
        p1 = self.env.p1
        if not p1["alive"]:
            return {"left": False, "right": False, "down": False, "up": False, "boost": False}, None
        x = torch.tensor([float(self.env.nn_features_p1.get(k, 0.0)) for k in FEATURE_KEYS], dtype=torch.float32, device=self.device)
        with torch.no_grad():
            logits, value = self.model(x.unsqueeze(0))
            logits = torch.clamp(torch.nan_to_num(logits.squeeze(0), nan=0.0, posinf=LOGIT_CLAMP, neginf=-LOGIT_CLAMP), -LOGIT_CLAMP, LOGIT_CLAMP)
            dx = torch.distributions.Categorical(logits=logits[0:3])
            dy = torch.distributions.Categorical(logits=logits[3:6])
            db = torch.distributions.Bernoulli(logits=logits[6])
            ax, ay, ab = dx.sample(), dy.sample(), db.sample()
            logp = dx.log_prob(ax) + dy.log_prob(ay) + db.log_prob(ab)
        action = {"left": int(ax.item()) == 0, "right": int(ax.item()) == 2, "down": int(ay.item()) == 0, "up": int(ay.item()) == 2, "boost": bool(ab.item() > 0.5)}
        rec = {"obs": x.detach(), "action_x": ax.detach(), "action_y": ay.detach(), "action_boost": ab.detach(), "logp": logp.detach(), "value": value.squeeze(0).detach()}
        return action, rec

    def _snapshot(self):
        return {
            "p1_radius": self.env.p1["radius"], "p2_radius": self.env.p2["radius"],
            "p1_alive": self.env.p1["alive"], "p2_alive": self.env.p2["alive"],
            "p1_dist_food": float(self.env.nn_features_p1.get("dist_to_food", 0.0)),
            "p1_tsf": float(self.env.nn_features_p1.get("time_since_last_food", 0.0)),
            "wins_p1": self.env.p1_wins, "wins_p2": self.env.p2_wins, "draws": self.env.draws,
        }

    def _reward(self, prev, done):
        # Reward shaping для обучения Александра.
        r = 0.05 * (self.env.p1["radius"] - prev["p1_radius"])
        if self.env.p1["alive"]:
            r += SURVIVAL_REWARD
            if (self.env.p1["vx"] ** 2 + self.env.p1["vy"] ** 2) <= 1e-6:
                r -= IDLE_PENALTY
            if float(self.env.nn_features_p1.get("can_be_eaten_now", 0.0)) > 0.5:
                r -= THREAT_PENALTY
        r += FOOD_PROGRESS_REWARD_COEF * (prev["p1_dist_food"] - float(self.env.nn_features_p1.get("dist_to_food", prev["p1_dist_food"])))
        if float(self.env.nn_features_p1.get("time_since_last_food", prev["p1_tsf"])) + 1e-9 < prev["p1_tsf"]:
            r += FOOD_EAT_BONUS
        if prev["p2_alive"] and (not self.env.p2["alive"]) and self.env.p1["alive"]:
            r += ALEX_ELIMINATION_BONUS
        if prev["p1_alive"] and (not self.env.p1["alive"]):
            r -= TERMINAL_LOSS_PENALTY
        if done:
            if self.env.p1_wins > prev["wins_p1"]:
                r += TERMINAL_WIN_REWARD
            elif self.env.p2_wins > prev["wins_p2"]:
                r -= TERMINAL_LOSS_PENALTY
            elif self.env.draws > prev["draws"]:
                r -= TERMINAL_DRAW_PENALTY
        return float(r)

    def _train(self):
        # PPO-обновление по накопленному rollout-буферу.
        if not self.rollout:
            return
        traj = self.rollout
        obs = torch.stack([t["obs"] for t in traj]).to(self.device)
        ax = torch.stack([t["action_x"] for t in traj]).to(self.device)
        ay = torch.stack([t["action_y"] for t in traj]).to(self.device)
        ab = torch.stack([t["action_boost"] for t in traj]).to(self.device)
        old_logp = torch.stack([t["logp"] for t in traj]).to(self.device)
        values = torch.stack([t["value"] for t in traj]).to(self.device)
        rewards = torch.tensor([t["reward"] for t in traj], dtype=torch.float32, device=self.device)
        dones = torch.tensor([t["done"] for t in traj], dtype=torch.float32, device=self.device)
        next_value = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        if dones[-1] < 0.5:
            x = torch.tensor([float(self.env.nn_features_p1.get(k, 0.0)) for k in FEATURE_KEYS], dtype=torch.float32, device=self.device)
            with torch.no_grad():
                _, next_value = self.model(x.unsqueeze(0))
                next_value = next_value.squeeze(0)
        adv = torch.zeros_like(rewards)
        gae = torch.tensor(0.0, dtype=torch.float32, device=self.device)
        rn = next_value
        for t in range(len(traj) - 1, -1, -1):
            mask = 1.0 - dones[t]
            delta = rewards[t] + PPO_GAMMA * rn * mask - values[t]
            gae = delta + PPO_GAMMA * PPO_LAMBDA * mask * gae
            adv[t] = gae
            rn = values[t]
        returns = adv + values
        adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
        self.model.train()
        n = len(traj)
        bs = max(1, min(PPO_MINIBATCH_SIZE, n))
        for _ in range(PPO_EPOCHS):
            perm = torch.randperm(n, device=self.device)
            for i in range(0, n, bs):
                idx = perm[i:i + bs]
                lo, nv = self.model(obs[idx])
                lo = torch.clamp(torch.nan_to_num(lo, nan=0.0, posinf=LOGIT_CLAMP, neginf=-LOGIT_CLAMP), -LOGIT_CLAMP, LOGIT_CLAMP)
                dx = torch.distributions.Categorical(logits=lo[:, 0:3])
                dy = torch.distributions.Categorical(logits=lo[:, 3:6])
                db = torch.distributions.Bernoulli(logits=lo[:, 6])
                nlogp = dx.log_prob(ax[idx]) + dy.log_prob(ay[idx]) + db.log_prob(ab[idx])
                ratio = torch.exp(torch.clamp(nlogp - old_logp[idx], -LOGP_DIFF_CLAMP, LOGP_DIFF_CLAMP))
                s1 = ratio * adv[idx]
                s2 = torch.clamp(ratio, 1.0 - PPO_CLIP, 1.0 + PPO_CLIP) * adv[idx]
                p_loss = -torch.min(s1, s2).mean()
                v_loss = torch.nn.functional.mse_loss(nv, returns[idx])
                ent = dx.entropy().mean() + dy.entropy().mean() + db.entropy().mean()
                loss = p_loss + PPO_VALUE_COEF * v_loss - PPO_ENTROPY_COEF * ent
                if not torch.isfinite(loss):
                    continue
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), PPO_MAX_GRAD_NORM)
                self.optim.step()
                self.loss = float(loss.detach().item())
        self.model.eval()
        self.avg_reward = float(rewards.mean().detach().item())
        self.rollout.clear()

    def _save_checkpoint(self):
        CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
        torch.save(
            {
                "model": self.model.state_dict(),
                "optimizer": self.optim.state_dict(),
                "episode": self.env.episode_count,
                "feature_keys": list(FEATURE_KEYS),
                "policy_out_dim": 7,
                "hidden_size": POLICY_HIDDEN,
            },
            CHECKPOINT_PATH,
        )

    def _load_checkpoint(self):
        if not CHECKPOINT_PATH.exists():
            return
        try:
            payload = torch.load(CHECKPOINT_PATH, map_location=self.device)
            if isinstance(payload, dict):
                ck_keys = payload.get("feature_keys")
                ck_out = payload.get("policy_out_dim")
                ck_hidden = payload.get("hidden_size")
                if ck_keys is not None and list(ck_keys) != list(FEATURE_KEYS):
                    print("[checkpoint] skipped: feature_keys mismatch")
                    return
                if ck_out is not None and int(ck_out) != 7:
                    print("[checkpoint] skipped: policy_out_dim mismatch")
                    return
                if ck_hidden is not None and int(ck_hidden) != POLICY_HIDDEN:
                    print("[checkpoint] skipped: hidden_size mismatch")
                    return
            self.model.load_state_dict(payload["model"] if isinstance(payload, dict) else payload)
            if isinstance(payload, dict) and "optimizer" in payload:
                self.optim.load_state_dict(payload["optimizer"])
            if isinstance(payload, dict):
                self.env.episode_count = max(self.env.episode_count, int(payload.get("episode", 0)))
                print(f"[checkpoint] loaded {CHECKPOINT_PATH.name} (episode={self.env.episode_count})")
        except Exception:
            print("[checkpoint] failed to load")

    def on_key_press(self, key, modifiers):
        if key == arcade.key.TAB:
            self.render_enabled = not self.render_enabled
            self.sim_acc = 0.0
        elif key in (arcade.key.EQUAL, arcade.key.NUM_ADD, arcade.key.UP):
            self.speed_hidden = min(1000.0, self.speed_hidden * 1.25)
        elif key in (arcade.key.MINUS, arcade.key.NUM_SUBTRACT, arcade.key.DOWN):
            self.speed_hidden = max(1.0, self.speed_hidden / 1.25)

    def on_update(self, delta_time):
        # Шаг симуляции/обучения с фиксированным SIM_DT.
        delta_time = min(delta_time, 0.05)
        sim_speed = self.speed_visible if self.render_enabled else self.speed_hidden
        self.sim_acc += delta_time * sim_speed
        steps = 0
        while self.sim_acc >= SIM_DT and steps < MAX_STEPS_PER_FRAME:
            prev = self._snapshot()
            a1, rec = self._policy_action()
            a2 = self._heuristic_bot_action()
            info = self.env.step(a1, a2, SIM_DT)
            done = bool(info.get("done", False))
            if rec is not None:
                rec["reward"] = self._reward(prev, done)
                rec["done"] = float(done)
                self.rollout.append(rec)
            if done or len(self.rollout) >= PPO_HORIZON:
                self._train()
            if done:
                self.env.reset()
            self.sim_acc -= SIM_DT
            steps += 1
        self.steps_per_second = steps / max(delta_time, 1e-6)

    def on_draw(self):
        # Отрисовка: полный рендер или компактный HUD в RENDER OFF.
        self.clear()
        if not self.render_enabled:
            p1_state = "A" if self.env.p1["alive"] else "D"
            p2_state = "A" if self.env.p2["alive"] else "D"
            buf_fill = min(len(self.rollout), PPO_HORIZON) / float(PPO_HORIZON)
            self.hud_off_1.text = (
                f"RENDER OFF | ep={self.env.episode_count} steps={self.env.total_steps} "
                f"sps={self.steps_per_second:.0f} x{self.speed_hidden:.1f}"
            )
            self.hud_off_2.text = (
                f"wins P1:{self.env.p1_wins} P2:{self.env.p2_wins} draw:{self.env.draws} "
                f"last:{self.env.last_winner}"
            )
            self.hud_off_3.text = (
                f"loss:{self.loss:.3f} rew:{self.avg_reward:.3f} "
                f"buf:{buf_fill*100:.0f}% t:{self.env.round_elapsed:.1f}s"
            )
            self.hud_off_4.text = (
                f"P1 r:{self.env.p1['radius']:.1f} {p1_state} | "
                f"P2 r:{self.env.p2['radius']:.1f} {p2_state}"
            )
            self.hud_off_1.draw()
            self.hud_off_2.draw()
            self.hud_off_3.draw()
            self.hud_off_4.draw()
            return
        arcade.draw_circle_outline(ARENA_CX, ARENA_CY, ARENA_R, arcade.color.WHITE, 3)
        for f in self.env.foods:
            arcade.draw_circle_filled(f["x"], f["y"], f["radius"], f["color"])
        if self.env.p1["alive"]:
            arcade.draw_circle_filled(self.env.p1["x"], self.env.p1["y"], self.env.p1["radius"], self.env.p1["color"])
        if self.env.p2["alive"]:
            arcade.draw_circle_filled(self.env.p2["x"], self.env.p2["y"], self.env.p2["radius"], self.env.p2["color"])
        self.hud.text = (
            f"ep={self.env.episode_count} steps={self.env.total_steps} "
            f"P1:{self.env.p1_wins} P2:{self.env.p2_wins} D:{self.env.draws} "
            f"loss={self.loss:.3f} rew={self.avg_reward:.3f} last={self.env.last_winner}"
        )
        self.hud.draw()

    def on_close(self):
        self._save_checkpoint()
        super().on_close()


def main():
    parser = argparse.ArgumentParser(description="1v1 arcade: Александр vs bot")
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()
    set_seed(args.seed)
    Game1v1()
    arcade.run()


if __name__ == "__main__":
    main()
