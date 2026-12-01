"""Section 2 · autoscaling policies.  YOU EDIT THIS FILE (policy_queue).

A policy is called every DECIDE_EVERY seconds with an observation and a dict it may use
as memory. It returns the number of workers it wants (the controller clamps to [MIN, MAX]).

    Obs fields:
      t            seconds since start
      waiting      tasks in the queue, not started
      running      tasks being served right now
      ready        workers that finished cold start and take work
      starting     workers still in cold start (they cost money, serve nothing)
      cpu          mean CPU utilisation of ready workers, 0..1
      cold_s       cold start of one worker, seconds (from your Section 1 result)
      capacity     tasks/s one ready worker can serve
"""
from __future__ import annotations

import math
from dataclasses import dataclass

MIN_WORKERS, MAX_WORKERS = 1, 16
DECIDE_EVERY = 5


@dataclass
class Obs:
    t: float
    waiting: int
    running: int
    ready: int
    starting: int
    cpu: float
    cold_s: float
    capacity: float


def policy_cpu(obs: Obs, mem: dict) -> int:
    """Baseline, shaped like the Kubernetes HPA: desired = ceil(current * metric / target),
    tolerance 10 %, scale-down only after the recommendation has stayed lower for 30 s."""
    target, tol, window = 0.60, 0.10, 30
    current = obs.ready + obs.starting
    ratio = obs.cpu / target
    desired = current if abs(ratio - 1) <= tol else math.ceil(current * ratio)
    hist = mem.setdefault("recs", [])
    hist.append((obs.t, desired))
    mem["recs"] = hist = [(t, d) for t, d in hist if obs.t - t <= window]
    if desired < current:
        desired = max(d for _, d in hist)
    return desired


DRAIN_S = 2          # clear the current backlog within ~2 s of capacity (SLO is 2 s of waiting)
HEADROOM = 2.0       # target capacity = 2x the forecast arrival rate (late work costs more than idle)
TREND_K = 1.5        # how far to extrapolate the arrival growth over one cold start
DOWN_WINDOW_S = 10   # scale down only to the highest recommendation of the last 10 s


def policy_queue(obs: Obs, mem: dict) -> int:
    """Scale on the work that is waiting (queue), not on CPU.

    1. Arrival rate now: what was served this step + how fast the queue grew since the last decision.
    2. Forecast: a worker asked for now is ready only after cold_s seconds, so size for the rate
       expected THEN (current rate + growth/s * cold_s). Longer cold start -> scale earlier.
    3. Workers = (forecast rate * headroom + backlog / DRAIN_S) / capacity of one worker.
       The controller compares this to ready + starting, so starting workers are counted once.
    4. Scale down slowly (max over a short window) to avoid paying cold start again on a dip.
    No trace-specific constants: only obs fields and the decision interval are used.
    """
    prev_waiting = mem.get("prev_waiting", obs.waiting)
    mem["prev_waiting"] = obs.waiting
    lam = max(0.0, obs.running + (obs.waiting - prev_waiting) / DECIDE_EVERY)      # tasks/s now

    prev_lam = mem.get("lam", lam)
    mem["lam"] = lam
    growth = max(0.0, (lam - prev_lam) / DECIDE_EVERY)                             # tasks/s per s
    lam_when_ready = lam + TREND_K * growth * obs.cold_s

    want = math.ceil((lam_when_ready * HEADROOM + obs.waiting / DRAIN_S) / obs.capacity)
    want = max(MIN_WORKERS, want)

    current = obs.ready + obs.starting
    recs = [(t, d) for t, d in mem.get("recs", []) if obs.t - t < DOWN_WINDOW_S] + [(obs.t, want)]
    mem["recs"] = recs
    if want < current:
        want = max(d for _, d in recs)
    return want


POLICIES = {"cpu": policy_cpu, "queue": policy_queue}
