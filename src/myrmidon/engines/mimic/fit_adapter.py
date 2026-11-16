"""MiMiCPy's force-matching fit, the engine of a parameter_fit stage, as engine-blind code
sees it."""

from __future__ import annotations

from myrmidon.core.validation import Check
from myrmidon.engines.gromacs.itp import BONDED_N_ATOMS, parse_itp_atoms, parse_itp_bonded
from myrmidon.engines.mimic import fit_collect, fm, fm_dataset, simulated
from myrmidon.engines.reading import Reading
from myrmidon.engines.registry import (
    EngineAdapter,
    FitReaders,
    ObservableReader,
    StageRender,
    StageText,
)

FEW_SNAPSHOTS = Check(id="FM_FEW_SNAPSHOTS", sources=(
    "https://mimic-project.org/en/latest/tutorials/acetone_tutorial.html",))


def _stage_text(request: StageRender) -> StageText:
    """A fit's input, and whether its stride leaves it too few snapshots to fit."""
    reading = fm.stride_count(request.values)
    n = reading.value
    findings = [FEW_SNAPSHOTS.finding(
        f"the fit's stride selects only {n} snapshot(s)",
        means="a parameter fit on fewer than 100 snapshots overfits them and validates poorly",
        suggestion="widen the stride, or collect more reference frames")] if (
        n is not None and n < 100) else []
    return StageText(fm.render_fminput(request.values, request.origin, request.header),
                     findings=reading.findings("fminput.dat") + findings)


def _compared(statistic: str):
    """(the context, a measuring call) -> its topology's forces compared with the reference
    (``fit_collect.force_comparison``), the number ``statistic`` of that comparison found."""
    def found(ctx, params):
        from myrmidon.engines.inputs import resolve_in_ws

        compared = fit_collect.force_comparison(
            ctx, *(resolve_in_ws(ctx, getattr(params, f)) for f in
                   ("topology", "structure", "forces", "fmdata", "qm_selection")),
            list(params.frames), params.label)
        compared.value = getattr(compared, statistic) if compared.ok else None
        if compared.ok and compared.value is None:
            compared.ok = False
            compared.summary = f"the comparison states no {statistic}: {compared.summary}"
        return compared
    return found


#: the two numbers a fit's force comparison states, in the atomic units mimicpy compares in
OBSERVABLE_READERS = {
    "force_rmse": ObservableReader(reads="forces", term="force RMSE", unit=fm.FORCE_UNITS,
                                   series=_compared("rmse"), of_any_run=True),
    "reference_force_rms": ObservableReader(reads="forces", term="reference force RMS",
                                            unit=fm.FORCE_UNITS, series=_compared("ref_rms"),
                                            of_any_run=True),
}

ADAPTER = EngineAdapter(
    name="mimicpy",
    observable_reader=OBSERVABLE_READERS.get,
    simulate=simulated.simulate,
    renders={"fminput": ("fm_input", ".dat")},
    render=lambda values, origin, header: fm.render_fminput(values, origin, header),
    stage_text=_stage_text,
    reads_key=lambda key: not key.startswith("&"),
    input_facts=fm.dataset_facts,
    resolve_layout=fit_collect.resolve_layout,
    layout_facts=fit_collect.layout_facts,
    stage_inputs=fit_collect.stage_inputs,
    job_findings=fit_collect.job_findings,
    size_walltime=fit_collect.size_walltime,
    build_job=fit_collect.build_job,
    collect_dataset=fm_dataset.collect_dataset,
    log_names=("fm.log",),
    is_log_text=lambda text: "Running Force matching in MiMiCPy" in text[:16384],
    is_log=lambda path: path.name == "fm.log" and path.is_file(),
    run_facts=lambda text: Reading(fm.parse_fm_log(text)),
    diagnose=fit_collect.diagnose_log,
    run_reads=fit_collect.FIT_INPUTS,
    checks=(FEW_SNAPSHOTS,),
    fit_readers=FitReaders(
        parse_fm_log=fm.parse_fm_log, parse_fmcheck_report=fm.parse_fmcheck_report,
        parse_optimization_results=fm.parse_optimization_results,
        parse_validation_force_residuals=fm.parse_validation_force_residuals,
        residuals_file=fm.VALIDATION_RESIDUALS_FILENAME, force_type_table=fm.force_type_table,
        unphysical_force_constants=fm.unphysical_force_constants,
        parse_itp_atoms=parse_itp_atoms, parse_itp_bonded=parse_itp_bonded,
        bonded_n_atoms=BONDED_N_ATOMS),
)
