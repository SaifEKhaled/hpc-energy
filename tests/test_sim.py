from hpcenergy.sim import Job, simulate


def job(i, submit, run, nodes, power=100.0, estimate=None, limit=None):
    return Job(job_id=i, submit=submit, run=run, limit=limit or run, nodes=nodes,
               power=power, estimate=power if estimate is None else estimate)


def starts(res):
    return {j.job_id: j.start for j in res.jobs}


def test_fcfs_when_everything_fits():
    res = simulate([job(1, 0, 10, 2), job(2, 1, 10, 2)], total_nodes=4)
    assert starts(res) == {1: 0, 2: 1}


def test_waits_for_nodes():
    res = simulate([job(1, 0, 10, 4), job(2, 1, 10, 1)], total_nodes=4)
    assert starts(res)[2] == 10


def test_backfill_short_job_does_not_delay_head():
    # 1 holds 3 of 4 nodes until t=10. Head (2) needs 4 -> reserved for t=10.
    # 3 needs 1 node and ends by t=10, so it backfills now; 4 would end later
    # and would steal the head's node, so it must wait.
    res = simulate([
        job(1, 0, 10, 3),
        job(2, 1, 10, 4),
        job(3, 2, 5, 1),
        job(4, 3, 50, 1),
    ], total_nodes=4)
    s = starts(res)
    assert s[3] == 2
    assert s[2] == 10
    assert s[4] >= 20


def test_scheduler_plans_with_limit_not_runtime():
    # Job 1 actually ends at 5 but asked for 100. A 50 s job can't backfill
    # in front of the head, because the scheduler expects the head at t=100.
    res = simulate([
        job(1, 0, 5, 3, limit=100),
        job(2, 1, 10, 4),
        job(3, 2, 50, 1, limit=200),
    ], total_nodes=4)
    s = starts(res)
    assert s[2] == 5      # head starts as soon as 1 really ends
    assert s[3] == 15     # 3 could not backfill: it would hold a node past t=100


def test_power_cap_uses_estimates():
    # plenty of nodes, but the budget only fits one job's *estimate* at a time
    res = simulate([job(1, 0, 10, 1, power=80, estimate=80),
                    job(2, 0, 10, 1, power=80, estimate=80)],
                   total_nodes=10, power_cap=100)
    assert sorted(starts(res).values()) == [0, 10]
    assert res.time_over(100) == 0


def test_underestimate_breaks_the_cap():
    # estimates say both fit (2 x 40 <= 100) but the real draw is 160
    res = simulate([job(1, 0, 10, 1, power=80, estimate=40),
                    job(2, 0, 10, 1, power=80, estimate=40)],
                   total_nodes=10, power_cap=100)
    assert sorted(starts(res).values()) == [0, 0]
    assert res.peak() == 160
    assert res.time_over(100) == 1.0


def test_estimate_above_cap_runs_alone_instead_of_deadlocking():
    res = simulate([job(1, 0, 10, 1, power=150, estimate=150), job(2, 0, 10, 1, power=10)],
                   total_nodes=10, power_cap=100)
    assert all(j.start >= 0 for j in res.jobs)


def test_short_plan_lets_a_job_backfill():
    # 1 holds 3 nodes until t=20 (limit 100), head 2 needs all 4. Job 3 runs
    # 15 s but asked for 200: planned with its limit it waits for the head,
    # planned with 15 s it ends before t=100 and backfills
    def run(plan):
        jobs = [job(1, 0, 20, 3, limit=100), job(2, 1, 10, 4), job(3, 2, 15, 1, limit=200)]
        jobs[2].plan = plan
        return starts(simulate(jobs, total_nodes=4))

    assert run(200.0)[3] == 30
    s = run(15.0)
    assert s[3] == 2
    assert s[2] == 20


def test_overrun_falls_back_to_limit():
    # job 1 is planned at 5 s but runs 30. At t=6 the scheduler must stop
    # trusting the plan, so the head's reservation moves to the limit (100)
    # and job 3 (60 s) can backfill
    jobs = [job(1, 0, 30, 3, limit=100), job(2, 6, 10, 4), job(3, 6, 60, 1, limit=60)]
    jobs[0].plan = 5.0
    s = starts(simulate(jobs, total_nodes=4))
    assert s[3] == 6
    assert s[2] == 66
