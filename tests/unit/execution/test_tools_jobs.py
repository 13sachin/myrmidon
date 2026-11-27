from myrmidon.core.tool import REGISTRY


def test_job_status_delivers_failed_refresh_evidence(ws_ctx, monkeypatch):
    from myrmidon.core.observation import JobState, model_view
    from myrmidon.execution.backend import JobSpec
    from myrmidon.execution.jobstore import open_jobstore

    observed = "2026-01-01T00:00:00+00:00"
    store = open_jobstore(ws_ctx.workspace)
    job = store.add(ws_ctx.backend.name, "42",
                    JobSpec(argv=["engine"], cwd=ws_ctx.workspace.root), meta={
                        "kind": "mimic", "observed_at": observed,
                        "backend_detail": "last backend response", "exit_signal": 9})
    store.update(job, JobState.RUNNING)
    polls = []

    def unavailable(handle, spec):
        polls.append(handle)
        raise OSError("scheduler unavailable")

    monkeypatch.setattr(ws_ctx.backend, "poll", unavailable)
    events = len(list(ws_ctx.workspace.ledger.events()))
    obs = REGISTRY.call("job_status", ws_ctx, {"job_id": job, "wait_seconds": 1})
    fresh = model_view(obs)["freshness"]["jobs"][0]
    assert polls == ["42"]
    assert (obs.ok, obs.state, obs.record) == (True, "RUNNING", False)
    assert (fresh["job_id"], fresh["observed_at"], fresh["refresh_status"],
            fresh["refresh_error"], fresh["backend_detail"], fresh["exit_signal"]) == (
        job, observed, "failed", "OSError: scheduler unavailable", "last backend response", 9)
    assert fresh["last_refresh_attempt_at"] > observed
    assert len(list(ws_ctx.workspace.ledger.events())) == events
