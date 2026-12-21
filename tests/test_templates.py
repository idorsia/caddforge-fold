"""User-supplied structural templates: alignment, normalization and engine inputs."""

from __future__ import annotations

import json
from pathlib import Path

import gemmi
import pytest
from caddforge.core.job import JobStatus
from conftest import SEQUENCE, write_template

from cadd_fold.templates import (
    TemplateError,
    TemplateSpec,
    align_template,
    align_to_sequence,
    prepare_templates,
    read_structure_sequences,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")
PARTNER = "GSHMKVLAAGIVGLPNVGKSTLFNALT"


def _run(config):
    from cadd_fold.predict import PredictWorkflow

    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    return job, workflow.run(job)


def _residues(path: Path) -> list[tuple[int, str]]:
    structure = gemmi.read_structure(str(path))
    return [(residue.seqid.num, residue.name) for residue in structure[0][0]]


# ---------------------------------------------------------------------------------------- alignment
def test_alignment_maps_truncations_gaps_and_mutations():
    mapping = align_to_sequence("KTAYIAKQ", SEQUENCE)
    assert mapping == list(range(1, 9))
    # A residue missing from the middle of the template is a gap, not a shift.
    gapped = SEQUENCE[:20] + SEQUENCE[21:]
    mapping = align_to_sequence(gapped, SEQUENCE)
    assert mapping[19] == 19 and mapping[20] == 21


@pytest.mark.parametrize("suffix", [".cif", ".pdb"])
def test_normalized_variants_are_numbered_on_the_declared_sequence(tmp_path, suffix):
    path = write_template(tmp_path / f"tpl{suffix}", first=3, missing=(20, 21), mutations={10: "W"}, offset=100)
    spec = TemplateSpec(path=path)
    alignment = align_template(spec, SEQUENCE)
    assert len(alignment.positions) == len(SEQUENCE) - 4
    assert alignment.positions[0] == 3 and 20 not in alignment.positions
    assert alignment.identical == len(alignment.positions) - 1
    (template,) = prepare_templates([spec], SEQUENCE, "A", tmp_path / "out", variants=("aligned", "identical"))

    aligned = _residues(template.files["aligned"])
    assert aligned[0] == (3, "THR") and (10, "TRP") in aligned
    assert not {20, 21} & {number for number, _ in aligned}
    identical = _residues(template.files["identical"])
    assert 10 not in {number for number, _ in identical}
    assert all(name == gemmi.expand_one_letter(SEQUENCE[number - 1], gemmi.ResidueKind.AA)
               for number, name in identical)

    for variant, expected in (("aligned", SEQUENCE[:9] + "W" + SEQUENCE[10:]), ("identical", SEQUENCE)):
        block = gemmi.cif.read(str(template.files[variant])).sole_block()
        assert gemmi.cif.as_string(block.find_value("_entity_poly.pdbx_seq_one_letter_code_can")) == expected
        assert len(block.find_values("_pdbx_poly_seq_scheme.seq_id")) == len(SEQUENCE)
        structure = gemmi.read_structure(str(template.files[variant]))
        assert [chain.name for chain in structure[0]] == ["A"]
        atoms = {atom.element.name for residue in structure[0][0] for atom in residue}
        assert "H" not in atoms and {"HOH", "SO4"}.isdisjoint(r.name for r in structure[0][0])
    assert template.record()["identity"] == pytest.approx(alignment.identity, abs=1e-4)


def test_unrelated_or_ambiguous_templates_are_rejected(tmp_path):
    unrelated = write_template(tmp_path / "unrelated.cif", PARTNER * 2, hetero=False)
    with pytest.raises(TemplateError, match="identity"):
        align_template(TemplateSpec(path=unrelated), SEQUENCE)
    dimer = write_template(tmp_path / "dimer.cif", other_chain=PARTNER)
    with pytest.raises(TemplateError, match="set chain_id"):
        align_template(TemplateSpec(path=dimer), SEQUENCE)
    with pytest.raises(TemplateError, match="no protein chain 'C'"):
        align_template(TemplateSpec(path=dimer, chain_id="C"), SEQUENCE)
    assert align_template(TemplateSpec(path=dimer, chain_id="A"), SEQUENCE).identity == 1.0
    short = write_template(tmp_path / "short.cif", first=50)
    with pytest.raises(TemplateError, match="coverage"):
        align_template(TemplateSpec(path=short, min_coverage=0.5), SEQUENCE)


def test_template_spec_validation(tmp_path):
    with pytest.raises(ValueError, match="PDB or mmCIF"):
        TemplateSpec(path=tmp_path / "model.sdf")
    with pytest.raises(ValueError, match="force_threshold_angstrom"):
        TemplateSpec(path=tmp_path / "x.cif", force=True)
    with pytest.raises(ValueError, match="only with force"):
        TemplateSpec(path=tmp_path / "x.cif", force_threshold_angstrom=2.0)


def test_structure_sequences_report_their_source(tmp_path):
    # Coordinates only: the unresolved residue is missing from the sequence.
    path = write_template(tmp_path / "tpl.pdb", missing=(20,))
    (observed,) = read_structure_sequences(path).values()
    assert observed.source == "observed_residues" and observed.sequence == SEQUENCE[:19] + SEQUENCE[20:]
    # An entity sequence (as in deposited mmCIF/SEQRES) includes unresolved residues.
    (template,) = prepare_templates([TemplateSpec(path=path)], SEQUENCE, "A", tmp_path / "out", variants=("identical",))
    (full,) = read_structure_sequences(template.files["identical"]).values()
    assert full.source == "entity_sequence" and full.sequence == SEQUENCE and full.observed == len(SEQUENCE) - 1


# ---------------------------------------------------------------------------------------- engines
def _config_with_template(predict_config, engine_entry, path: Path, **spec):
    return predict_config(
        protein_chains=[{"chain_ids": ["A"], "sequence": SEQUENCE,
                         "unpaired_msa_path": str(path.parent / "receptor_A.a3m"),
                         "templates": [{"path": str(path), **spec}]}],
        engines=[engine_entry("openfold3"), engine_entry("boltz"), engine_entry("rf3")],
    )


def _invocations(job, engine: str) -> list:
    calls = []
    for path in sorted(Path(job.run_directory).glob(f"results/predict/engine/{engine}/outputs/**/invocation.json")):
        payload = json.loads(path.read_text())
        calls.extend(payload if isinstance(payload, list) else [payload])
    return calls


def test_every_engine_receives_its_template_variant(predict_config, engine_entry, predict_inputs):
    path = write_template(predict_inputs["root"] / "xtal.cif", first=2, missing=(30,), mutations={10: "W"})
    job, result = _run(_config_with_template(predict_config, engine_entry, path))
    assert result.status == JobStatus.COMPLETED, result.metrics

    (openfold,) = _invocations(job, "openfold3")
    (of3_template,) = openfold["templates"].values()
    assert of3_template["sequence"][9] == "W"  # aligned variant keeps template residues
    boltz = _invocations(job, "boltz")[0]
    (boltz_template,) = boltz["inputs"]["q00001"]["templates"]
    assert boltz_template["chain_id"] == ["A"] and boltz_template["template_id"] == ["A"]
    assert boltz_template["sequence"] == of3_template["sequence"]
    rf3 = _invocations(job, "rf3")[0]
    rf3_template = rf3["templates"]["q00001:A"]
    assert rf3_template["sequence"] == SEQUENCE  # identical variant: RF3's query sequence stays declared
    assert rf3_template["residues"] == len(SEQUENCE) - 3  # residue 1, 30 unresolved; 10 not identical

    provenance = json.loads(Path(result.paths["provenance"]).read_text())
    (reviewed,) = provenance["reviewed_inputs"]["templates"]
    assert reviewed["coverage"] == pytest.approx((len(SEQUENCE) - 2) / len(SEQUENCE), abs=1e-4)
    engines = {engine["engine"]: engine for engine in provenance["engines"]}
    assert engines["openfold3"]["template_usage"]["status"] == "verified"
    assert {engine["templates"][0]["variant"] for engine in engines.values()} == {"aligned", "identical"}
    assert engines["rf3"]["templates"][0]["variant"] == "identical"
    assert not any("template" in note for engine in engines.values() for note in engine["unsupported_inputs"])
    # Normalized templates are published with the predictions for traceability.
    published = Path(result.paths["predictions_dir"]) / "inputs" / "templates"
    assert any(published.glob("normalized/*/template_*_aligned.cif"))
    assert any(published.glob("source/*_xtal.cif"))


def test_template_skipped_by_openfold3_is_reported(predict_config, engine_entry, predict_inputs, monkeypatch):
    path = write_template(predict_inputs["root"] / "xtal.cif")
    config = _config_with_template(predict_config, engine_entry, path)
    config.engines = [config.engines[0]]
    monkeypatch.setenv("FAKE_OF3_REJECT_TEMPLATE", "")
    from cadd_fold.predict import PredictWorkflow

    workflow = PredictWorkflow(config)
    job = workflow.prepare_job()
    templates = workflow._prepare_templates(job.metadata["reviewed_inputs"], predict_inputs["root"] / "probe")
    # OpenFold3 stages templates under their collision-free content key (an
    # underscore-free stem); the fake preprocessor rejects by that staged stem.
    stem = templates[0][0].files["aligned"].stem
    stem = stem.removeprefix("template_").removesuffix("_aligned")
    monkeypatch.setenv("FAKE_OF3_REJECT_TEMPLATE", stem)
    result = workflow.run(job)
    provenance = json.loads(Path(result.paths["provenance"]).read_text())
    (engine,) = provenance["engines"]
    assert engine["template_usage"]["not_selected"] == [stem]
    assert any(stem in note for note in engine["unsupported_inputs"])


def test_boltz_force_and_homomer_binding(predict_config, engine_entry, predict_inputs):
    path = write_template(predict_inputs["root"] / "xtal.cif")
    config = predict_config(
        protein_chains=[{"chain_ids": ["A", "B"], "sequence": SEQUENCE,
                         "unpaired_msa_path": str(predict_inputs["msa"]),
                         "templates": [{"path": str(path), "force": True, "force_threshold_angstrom": 2.0}]}],
        pocket_residues=[],
        engines=[engine_entry("boltz"), engine_entry("rf3")],
    )
    job, result = _run(config)
    assert result.status == JobStatus.COMPLETED, result.metrics
    (template,) = _invocations(job, "boltz")[0]["inputs"]["q00001"]["templates"]
    assert template["chain_id"] == ["A", "B"] and template["template_id"] == ["A", "A"]
    assert template["force"] is True and template["threshold"] == 2.0
    rf3 = _invocations(job, "rf3")[0]["templates"]
    assert {"q00001:A", "q00001:B"} <= set(rf3)
    provenance = json.loads(Path(result.paths["provenance"]).read_text())
    rf3_notes = next(e for e in provenance["engines"] if e["engine"] == "rf3")["unsupported_inputs"]
    assert any("template force" in note for note in rf3_notes)


def test_template_problems_fail_at_submission(predict_config, engine_entry, predict_inputs):
    from cadd_fold.predict import PredictWorkflow

    unrelated = write_template(predict_inputs["root"] / "unrelated.cif", PARTNER * 2)
    with pytest.raises(ValueError, match="Chain A: .*identity"):
        PredictWorkflow(_config_with_template(predict_config, engine_entry, unrelated)).prepare_job()
    with pytest.raises(ValueError, match="not found"):
        PredictWorkflow(
            _config_with_template(predict_config, engine_entry, predict_inputs["root"] / "absent.cif")
        ).prepare_job()


def test_changed_template_after_review_is_rejected(predict_config, engine_entry, predict_inputs):
    from cadd_fold.predict import PredictWorkflow

    path = write_template(predict_inputs["root"] / "xtal.cif")
    workflow = PredictWorkflow(_config_with_template(predict_config, engine_entry, path))
    job = workflow.prepare_job()
    write_template(path, missing=(5,))
    result = workflow.run(job)
    assert result.status == JobStatus.FAILED
    assert "changed after review" in result.metrics["error"]
