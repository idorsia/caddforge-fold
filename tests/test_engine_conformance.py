"""Every registered engine adapter passes the shared conformance checks.

A new engine is covered as soon as it is registered; registering one without a
fake engine for these tests fails ``test_every_registered_engine_has_a_fake``.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from caddforge.core.job import JobStatus
from conftest import FAKE_ENGINES, SEQUENCE

from cadd_fold.engines import ENGINES, ChainInput, ComplexRequest, create_engine
from cadd_fold.engines import conformance as kit

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
ENGINE_IDS = sorted(ENGINES)


def test_every_registered_engine_has_a_fake():
    assert set(ENGINES) == set(FAKE_ENGINES)


def _adapter(engine_id: str, engine_entry, seeds=(3, 4)):
    settings = kit.check_settings(engine_id, {**engine_entry(engine_id), "seeds": list(seeds)})
    assets = {asset.name: Path(asset.path) for asset in settings.assets()}
    return create_engine(settings, assets, {name: "0" * 64 for name in assets})


def _monomer_requests(predict_inputs) -> list[ComplexRequest]:
    from cadd_fold.chemistry import load_microstates
    from cadd_fold.msa import validate_msa

    msa = predict_inputs["msa"]
    chain = ChainInput(("A",), SEQUENCE, msa, None, validate_msa(msa, SEQUENCE))
    return [
        ComplexRequest(f"q{index:05d}", microstate, (chain,), "L", pocket=(("A", 12), ("A", 15)))
        for index, microstate in enumerate(load_microstates(predict_inputs["ligands"]), start=1)
    ]


@pytest.mark.parametrize("engine_id", ENGINE_IDS)
def test_settings_contract(engine_id, engine_entry):
    kit.check_settings(engine_id, engine_entry(engine_id))


@pytest.mark.parametrize("engine_id", ENGINE_IDS)
def test_template_inputs_contract(engine_id, engine_entry, predict_inputs, tmp_path):
    from dataclasses import replace

    from conftest import write_template

    from cadd_fold.templates import TEMPLATE_VARIANTS, TemplateSpec, prepare_templates

    spec = TemplateSpec(path=write_template(tmp_path / "xtal.cif", missing=(7,), mutations={3: "W"}))
    templates = tuple(prepare_templates([spec], SEQUENCE, "A", tmp_path / "prepared", variants=TEMPLATE_VARIANTS))
    requests = [replace(request, chains=tuple(replace(chain, templates=templates) for chain in request.chains))
                for request in _monomer_requests(predict_inputs)]
    engine = _adapter(engine_id, engine_entry)
    engine.prepare(tmp_path / "work", tmp_path / "cache")
    kit.check_inputs(engine, requests, tmp_path / "inputs")
    provenance = kit.check_provenance(engine)
    assert provenance["templates"] and provenance["capabilities"]["templates"]

    # Dropping a template without staging it violates the contract.
    silent = _adapter(engine_id, engine_entry)
    silent.prepare(tmp_path / "work2", tmp_path / "cache")
    silent.stage_template = lambda template, root: template.files["aligned"]  # unstaged source file
    with pytest.raises(kit.ConformanceError, match="template"):
        kit.check_inputs(silent, requests, tmp_path / "inputs2")


@pytest.mark.parametrize("engine_id", ENGINE_IDS)
@pytest.mark.parametrize("seeds", [(3,), (3, 4, 5)])
def test_inputs_and_invocations_contract(engine_id, seeds, engine_entry, predict_inputs, tmp_path):
    engine = _adapter(engine_id, engine_entry, seeds)
    engine.prepare(tmp_path / "work", tmp_path / "cache")
    inputs = kit.check_inputs(engine, _monomer_requests(predict_inputs), tmp_path / "inputs")
    environment = kit.fake_environment(tmp_path / "env", (FAKE_ENGINES[engine_id][2],))
    kit.check_invocations(engine, environment, inputs, tmp_path / "outputs")
    kit.check_provenance(engine)


@pytest.mark.parametrize("engine_id", ENGINE_IDS)
def test_heteromer_inputs_stage_paired_alignments(engine_id, engine_entry, predict_inputs, tmp_path):
    from test_engines import _heteromer_request

    engine = _adapter(engine_id, engine_entry)
    request = _heteromer_request(tmp_path, predict_inputs)
    kit.check_inputs(engine, [request], tmp_path / "inputs")
    roles = {item["role"] for item in engine.staged_msa_provenance()}
    assert "paired" in roles if engine.capabilities().paired_msa else "unpaired" in roles


@pytest.mark.parametrize("engine_id", ENGINE_IDS)
def test_outputs_and_provenance_contract_end_to_end(engine_id, engine_entry, predict_config, tmp_path):
    """Run the fake engine through fold/predict and re-check its native outputs."""
    from cadd_fold.chemistry import load_microstates
    from cadd_fold.predict import PredictWorkflow

    config = predict_config(engines=[{**engine_entry(engine_id), "seeds": [3, 4]}])
    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    result = workflow.run(job)
    assert result.status == JobStatus.COMPLETED, (result.metrics, result.extra)
    provenance = json.loads(Path(result.paths["provenance"]).read_text())["engines"][0]
    assert kit.REQUIRED_PROVENANCE <= set(provenance)
    reviewed = job.metadata["reviewed_inputs"]
    chains = workflow._verified_chains(reviewed)
    requests = workflow._requests(chains, load_microstates(config.ligands_path), reviewed)
    engine = _adapter(engine_id, engine_entry, (3, 4))
    outputs = Path(result.paths["predictions_dir"]) / "engine" / engine_id / "outputs"
    predictions = engine.parse(outputs, requests)
    kit.check_predictions(engine, predictions, requests)
    assert {(p.query_id, p.seed, p.sample) for p in predictions} == engine.expected_members(requests)


def test_checks_reject_contract_violations(engine_entry, predict_inputs, tmp_path):
    """The kit itself fails on the violations it exists to catch."""
    engine = _adapter("rf3", engine_entry)
    requests = _monomer_requests(predict_inputs)
    engine.note_unsupported = lambda description: None  # simulate silently dropping the pocket
    with pytest.raises(kit.ConformanceError, match="pocket"):
        kit.check_inputs(engine, requests, tmp_path / "inputs")
    del engine
    engine = _adapter("boltz", engine_entry)
    engine.prepare(tmp_path / "work", tmp_path / "cache")
    engine.settings.extra_args.append("--use_msa_server")
    inputs = engine.write_inputs(requests, tmp_path / "boltz")
    with pytest.raises(kit.ConformanceError, match="MSA server"):
        kit.check_invocations(engine, kit.fake_environment(tmp_path / "env", ("boltz",)), inputs, tmp_path / "out")
