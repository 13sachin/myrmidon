from myrmidon.core.tool import REGISTRY
from myrmidon.execution.tools_jobs import JobStatusParams


def test_a_job_status_of_an_id_the_study_does_not_hold_names_its_code_and_job_id(ws_ctx):
    obs = REGISTRY.call("job_status", ws_ctx, {"job_id": "job-absent"})
    assert (obs.error.code, obs.error.hint.split(":")[0] in JobStatusParams.model_fields) == (
        "JOB_NOT_FOUND", True)
