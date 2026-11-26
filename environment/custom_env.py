"""Cancer care pathway coordinator: a custom Gymnasium environment.

The agent is a care coordinator at a district hospital in Rwanda. A cohort of
patients with suspected cancer moves through a diagnostic pathway. Capacity is
limited (imaging, CT, referral/treatment slots) and every step a patient waits
costs reward, more so for urgent patients. The mission: reduce delays in
starting treatment for non-communicable diseases such as cancer.

Pathway (stage ids):
 0 Registered -> 1 Triaged -> 2 Consulted -> 3 Imaging pending -> 4 Results ready
   -> (conclusive)   7 Ready to refer
   -> (inconclusive) 5 Needs CT -> 6 CT pending -> 7 Ready to refer
 7 Ready to refer -> 8 Referred -> 9 Treatment started (terminal for the patient)

Actions (Discrete 7). Inside each action the MOST URGENT eligible patient is served
(ties broken by longest wait):
 0 Wait | 1 Triage (0->1) | 2 Consult (1->2) | 3 Order imaging/biopsy (2->3)
 4 Review results (4->7 or 5) | 5 Order CT (5->6) | 6 Refer to higher facility (7->8)
"""
from __future__ import annotations

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from environment.reward import compute_reward

# ---- stages -----------------------------------------------------------------
REGISTERED, TRIAGED, CONSULTED, IMAGING_PENDING, RESULTS_READY = 0, 1, 2, 3, 4
NEEDS_CT, CT_PENDING, READY_REFER, REFERRED, TREATED = 5, 6, 7, 8, 9
N_ACTIVE_STAGES = 9  # 0..8 (TREATED is terminal and not observed as a queue)
STAGE_NAMES = ["Registered", "Triage", "Consult", "Imaging\npending", "Results\nready",
               "Needs\nCT", "CT\npending", "Ready to\nrefer", "Referred", "Treated"]

# ---- actions ----------------------------------------------------------------
WAIT, TRIAGE, CONSULT, ORDER_IMAGING, REVIEW_RESULTS, ORDER_CT, REFER = range(7)
ACTION_NAMES = ["Wait", "Triage", "Consult", "Order imaging/biopsy",
                "Review results", "Order CT", "Refer"]
# required stage for each action (action 0 has none)
ACTION_STAGE = {TRIAGE: REGISTERED, CONSULT: TRIAGED, ORDER_IMAGING: CONSULTED,
                REVIEW_RESULTS: RESULTS_READY, ORDER_CT: NEEDS_CT, REFER: READY_REFER}

# ---- simulation parameters (assumptions, stated in the report) ---------------
IMAGING_CAP, CT_CAP, TREAT_CAP = 2, 1, 2          # concurrent slots
IMAGING_TURN, CT_TURN, TREAT_TURN = 3, 4, 3       # max turnaround steps
P_INCONCLUSIVE = 0.35                             # imaging inconclusive -> CT needed
WORSEN_AFTER = {1: 70, 2: 55, 3: 40}              # wait steps before condition worsens
N_MAX = 12                                        # max patients per episode
MAX_WAIT = 100.0                                  # for normalising waiting time


class CancerPathwayEnv(gym.Env):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 6}

    def __init__(self, render_mode: str | None = None, max_steps: int = 120,
                 n_patients: tuple[int, int] = (8, 12)):
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.n_patients = n_patients
        self.action_space = spaces.Discrete(7)
        # 9 counts + 9 urgent counts + 9 max waits + 3 free capacities + time + fraction treated
        self.observation_space = spaces.Box(0.0, 1.0, shape=(32,), dtype=np.float32)
        self.patients: list[dict] = []
        self.step_count = 0
        self.last_action = None
        self.last_valid = True
        self.ep_return = 0.0
        self._renderer = None

    # ---- helpers -------------------------------------------------------------
    def _untreated(self):
        return [p for p in self.patients if not p["treated"]]

    def _count(self, stage):
        return sum(1 for p in self._untreated() if p["stage"] == stage)

    def _capacity_ok(self, action):
        if action == ORDER_IMAGING:
            return self._count(IMAGING_PENDING) < IMAGING_CAP
        if action == ORDER_CT:
            return self._count(CT_PENDING) < CT_CAP
        if action == REFER:
            return self._count(REFERRED) < TREAT_CAP
        return True

    def _candidate(self, action):
        """Most urgent (then longest-waiting) patient eligible for this action."""
        if action == WAIT or not self._capacity_ok(action):
            return None
        pool = [p for p in self._untreated() if p["stage"] == ACTION_STAGE[action]]
        if not pool:
            return None
        return max(pool, key=lambda p: (p["urgency"], p["wait_time"]))

    def _apply(self, action, p):
        rng = self.np_random
        if action == TRIAGE:
            p["stage"] = TRIAGED
        elif action == CONSULT:
            p["stage"] = CONSULTED
        elif action == ORDER_IMAGING:
            p["stage"], p["timer"] = IMAGING_PENDING, int(rng.integers(1, IMAGING_TURN + 1))
        elif action == REVIEW_RESULTS:
            p["stage"] = NEEDS_CT if rng.random() < P_INCONCLUSIVE else READY_REFER
        elif action == ORDER_CT:
            p["stage"], p["timer"] = CT_PENDING, int(rng.integers(2, CT_TURN + 1))
        elif action == REFER:
            p["stage"], p["timer"] = REFERRED, TREAT_TURN

    def _obs(self):
        counts = np.zeros(N_ACTIVE_STAGES, dtype=np.float32)
        urgent = np.zeros(N_ACTIVE_STAGES, dtype=np.float32)
        maxwait = np.zeros(N_ACTIVE_STAGES, dtype=np.float32)
        for p in self._untreated():
            s = p["stage"]
            counts[s] += 1
            urgent[s] += p["urgency"] == 3
            maxwait[s] = max(maxwait[s], p["wait_time"])
        free = np.array([
            (IMAGING_CAP - self._count(IMAGING_PENDING)) / IMAGING_CAP,
            (CT_CAP - self._count(CT_PENDING)) / CT_CAP,
            (TREAT_CAP - self._count(REFERRED)) / TREAT_CAP], dtype=np.float32)
        n_total = max(len(self.patients), 1)
        frac_treated = sum(p["treated"] for p in self.patients) / n_total
        obs = np.concatenate([counts / N_MAX, urgent / N_MAX, np.clip(maxwait / MAX_WAIT, 0, 1), free,
                              [self.step_count / self.max_steps, frac_treated]]).astype(np.float32)
        return np.clip(obs, 0.0, 1.0)

    # ---- gymnasium API ---------------------------------------------------------
    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        rng = self.np_random
        n = int(rng.integers(self.n_patients[0], self.n_patients[1] + 1))
        self.patients = []
        for i in range(n):
            stage = int(rng.choice([0, 1, 2, 3, 4], p=[0.45, 0.2, 0.15, 0.1, 0.1]))
            if stage == IMAGING_PENDING and self._count(IMAGING_PENDING) >= IMAGING_CAP:
                stage = CONSULTED
            self.patients.append({
                "id": i, "stage": stage, "urgency": int(rng.choice([1, 2, 3], p=[0.4, 0.35, 0.25])),
                "wait_time": int(rng.integers(0, 8)) + 3 * stage, "treated": False,
                "just_worsened": False, "worsened": False,
                "timer": int(rng.integers(1, IMAGING_TURN + 1)) if stage == IMAGING_PENDING else 0})
        self.step_count, self.last_action, self.last_valid, self.ep_return = 0, None, True, 0.0
        if self.render_mode == "human":
            self.render()
        return self._obs(), {}

    def step(self, action):
        action = int(action)
        self.step_count += 1
        for p in self.patients:
            p["just_worsened"] = False
        treated_now, progress, wasted, valid = [], 0, 0, True

        useful_exists = any(self._candidate(a) is not None for a in range(1, 7))
        if action == WAIT:
            wasted = int(useful_exists)           # idle although something useful was possible
        else:
            p = self._candidate(action)
            if p is None:
                valid = False                     # skips a step or capacity is full
            else:
                self._apply(action, p)
                progress = 1

        # time passes for everyone still untreated
        for p in self._untreated():
            p["wait_time"] += 1
            if p["stage"] in (IMAGING_PENDING, CT_PENDING, REFERRED):
                p["timer"] -= 1
                if p["timer"] <= 0:
                    if p["stage"] == IMAGING_PENDING:
                        p["stage"] = RESULTS_READY
                    elif p["stage"] == CT_PENDING:
                        p["stage"] = READY_REFER
                    else:                          # referral done -> treatment starts
                        p["stage"], p["treated"] = TREATED, True
                        treated_now.append(p)
            if not p["treated"] and not p["worsened"] and p["wait_time"] > WORSEN_AFTER[p["urgency"]]:
                p["worsened"] = p["just_worsened"] = True
                p["urgency"] = min(3, p["urgency"] + 1)

        reward = compute_reward(self.patients, valid, treated_now, wasted, progress)
        self.ep_return += reward
        self.last_action, self.last_valid = action, valid

        terminated = all(p["treated"] for p in self.patients)
        truncated = (not terminated) and self.step_count >= self.max_steps
        treated_waits = [p["wait_time"] for p in self.patients if p["treated"]]
        info = {"n_treated": len(treated_waits), "n_patients": len(self.patients),
                "n_worsened": sum(p["worsened"] for p in self.patients),
                "mean_wait_treated": float(np.mean(treated_waits)) if treated_waits else 0.0,
                "action_valid": valid}
        if self.render_mode == "human":
            self.render()
        return self._obs(), float(reward), terminated, truncated, info

    # ---- rendering ---------------------------------------------------------------
    def render(self):
        if self.render_mode is None:
            return None
        from environment.rendering import PathwayRenderer
        if self._renderer is None:
            self._renderer = PathwayRenderer(self.render_mode, self.metadata["render_fps"])
        return self._renderer.draw(self)

    def close(self):
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None