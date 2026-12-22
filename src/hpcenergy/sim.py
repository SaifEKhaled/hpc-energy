"""Power-capped scheduling: what is a power prediction worth?

Replays a real workload through FCFS + EASY backfill with two resources:
nodes and a facility power cap. The scheduler never sees the truth:

  * it plans with a runtime estimate, by default the requested time limit
    (jobs actually end at run_time); a job that outlives its estimate is
    assumed to run to its limit,
  * it budgets power with an *estimate* per job (the thing being compared),

while the simulated machine draws each job's *measured* mean power.

A pessimistic estimate never breaks the cap but leaves power unused, so jobs
wait. An optimistic one keeps queues short but the real draw overshoots the
cap. The question is where each estimator lands between those two.

Simplifications, stated so nobody has to dig for them: each job draws a
constant power (its measured mean) for its whole run; only the exclusive jobs
in PM100 are replayed, on the full 980 nodes; one queue, no priorities or
fair-share; backfill looks at most `bf_depth` jobs deep (like Slurm's
bf_max_job_test).
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np


@dataclass
class Job:
    job_id: int
    submit: float      # seconds from simulation start
    run: float         # actual runtime, s
    limit: float       # requested time limit, s (what the scheduler plans with)
    nodes: int
    power: float       # actual power draw, W (whole job)
    estimate: float    # power the scheduler budgets, W (whole job)
    plan: float | None = None  # runtime the scheduler plans with, s; None = limit
    start: float = -1.0

    def __post_init__(self) -> None:
        if self.plan is None:
            self.plan = self.limit


@dataclass
class Result:
    jobs: list[Job]
    timeline: list[tuple[float, float]] = field(default_factory=list)  # (time, actual W)

    def waits(self) -> np.ndarray:
        return np.array([j.start - j.submit for j in self.jobs])

    def bounded_slowdown(self, tau: float = 600.0) -> np.ndarray:
        # standard metric: (wait + run) / max(run, tau), floored at 1
        w, r = self.waits(), np.array([j.run for j in self.jobs])
        return np.maximum(1.0, (w + r) / np.maximum(r, tau))

    def time_over(self, cap: float) -> float:
        """Fraction of time the actual draw exceeded the cap."""
        t = np.array([a for a, _ in self.timeline])
        p = np.array([b for _, b in self.timeline])
        if len(t) < 2:
            return 0.0
        dt = np.diff(t)
        return float(np.sum(dt[p[:-1] > cap]) / np.sum(dt))

    def peak(self) -> float:
        return max(p for _, p in self.timeline)


def simulate(jobs: list[Job], total_nodes: int, power_cap: float = float("inf"),
             bf_depth: int = 100) -> Result:
    jobs = sorted(jobs, key=lambda j: (j.submit, j.job_id))
    for j in jobs:
        if j.nodes > total_nodes:
            raise ValueError(f"job {j.job_id} needs {j.nodes} nodes > {total_nodes}")
        # a job whose estimate alone exceeds the cap could never start; budget it
        # at the cap so it runs alone instead of deadlocking the queue
        j.estimate = min(j.estimate, power_cap)

    free_nodes = total_nodes
    budget_used = 0.0   # sum of estimates of running jobs
    actual = 0.0        # sum of actual power of running jobs
    queue: list[Job] = []
    running: list[tuple[float, int, Job]] = []  # (actual end, id, job) heap
    timeline: list[tuple[float, float]] = [(0.0, 0.0)]
    i, now = 0, 0.0

    def start(j: Job) -> None:
        nonlocal free_nodes, budget_used, actual
        j.start = now
        free_nodes -= j.nodes
        budget_used += j.estimate
        actual += j.power
        heapq.heappush(running, (now + j.run, j.job_id, j))

    def planned_end(j: Job) -> float:
        end = j.start + j.plan
        return end if end > now else j.start + j.limit

    def fits(j: Job) -> bool:
        return j.nodes <= free_nodes and budget_used + j.estimate <= power_cap + 1e-6

    def schedule() -> None:
        # FCFS head
        while queue and fits(queue[0]):
            start(queue.pop(0))
        if not queue:
            return
        # EASY: reserve the earliest time the head fits, from the planned end
        # times of the running jobs
        head = queue[0]
        ends = sorted((planned_end(j), j.nodes, j.estimate) for _, _, j in running)
        n, b, shadow = free_nodes, budget_used, float("inf")
        for t_end, nn, ee in ends:
            n += nn
            b -= ee
            if head.nodes <= n and b + head.estimate <= power_cap + 1e-6:
                shadow = t_end
                break
        # resources left over at the shadow time once the head has started
        spare_nodes = n - head.nodes
        spare_power = power_cap - (b + head.estimate)

        k = 1
        while k < len(queue) and k <= bf_depth:
            j = queue[k]
            if fits(j):
                ends_before_shadow = now + j.plan <= shadow
                fits_beside_head = j.nodes <= spare_nodes and j.estimate <= spare_power + 1e-6
                if ends_before_shadow or fits_beside_head:
                    queue.pop(k)
                    start(j)
                    if not ends_before_shadow:
                        spare_nodes -= j.nodes
                        spare_power -= j.estimate
                    continue
            k += 1

    while i < len(jobs) or running:
        next_submit = jobs[i].submit if i < len(jobs) else float("inf")
        next_end = running[0][0] if running else float("inf")
        now = min(next_submit, next_end)
        # all completions at this instant first, then all arrivals
        while running and running[0][0] <= now:
            _, _, j = heapq.heappop(running)
            free_nodes += j.nodes
            budget_used -= j.estimate
            actual -= j.power
        while i < len(jobs) and jobs[i].submit <= now:
            queue.append(jobs[i])
            i += 1
        schedule()
        timeline.append((now, actual))

    return Result(jobs, timeline)
