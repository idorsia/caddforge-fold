"""RoseTTAFold3 adapter (rc-foundry 1.0.0, ``rf3 fold``).

All requests of a job are examples of one input JSON, so one process predicts
every complex. RF3 takes one model ``seed`` per process (Hydra override), so each
configured seed is one invocation; ``diffusion_batch_size`` structures are drawn
from one trunk pass per seed.

MSA reuse: RF3 reads one A3M per chain and pairs heteromer alignments itself by
the ``TaxID=`` annotation of the A3M headers. ColabFold's alignments carry no
TaxID annotations, so the cached unpaired A3Ms alone would never pair. For
heteromers with cached paired A3Ms the adapter therefore writes one derived A3M
per entity: the query, then ColabFold's paired rows annotated with a TaxID that
is unique per paired row and identical across the entities (so RF3 pairs exactly
the rows ColabFold paired), then the unpaired rows without annotation (RF3
keeps those unpaired). Single-entity receptors receive the unpaired A3M as is.

Not supported by the RF3 inference API and therefore reported in provenance
rather than silently dropped: pocket constraints (RF3 places the ligand
unconditioned).

Templates: RF3 conditions a chain on known coordinates of the input structure
(``template_selection``). A templated chain is therefore given as the
``identical`` normalized template (only residues identical to the declared
sequence, entity sequence equal to the declared sequence) with unresolved
residues added without coordinates; one template per chain.

Early stopping is disabled by default: RF3 otherwise writes no structure for
examples whose first-recycle pLDDT is below its threshold, which would make the
ensemble incomplete.

Reference: https://github.com/RosettaCommons/foundry/tree/production/models/rf3
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from caddforge.core.env_cache import PackedEnvironment
from pydantic import Field, field_validator

from ..msa import read_a3m_records
from .base import (
    BaseEngine,
    ComplexRequest,
    EngineAsset,
    EngineCapabilities,
    EngineError,
    EngineInvocation,
    RawPrediction,
    ranked_prediction,
    read_confidence,
)
from .settings import EngineSettingsBase, reject_owned_options

RANKING_METRIC = "ranking_score"
INPUTS_FILE = "inputs.json"
TEMPLATE_DIRECTORY = "templates"
#: TaxIDs given to ColabFold's paired rows; offset keeps them distinct from real NCBI ids.
PAIRED_TAXID_OFFSET = 900_000_000
_OWNED_OVERRIDES = {
    "inputs": "the adapter",
    "out_dir": "the adapter",
    "ckpt_path": "checkpoint_path",
    "seed": "seeds",
    "diffusion_batch_size": "diffusion_samples",
    "n_recycles": "n_recycles",
    "num_steps": "num_steps",
    "early_stopping_plddt_threshold": "early_stopping_plddt_threshold",
    "dump_predictions": "the adapter",
    "compress_outputs": "the adapter (mmCIF)",
    "skip_existing": "the adapter",
    "inference_engine": "the adapter",
    "triangle_attention_backend": "triangle_attention_backend",
    "dense_attention_backend": "dense_attention_backend",
    "raise_if_missing_msa_for_protein_of_length_n": "the adapter (MSA presence is enforced)",
}


class RF3Settings(EngineSettingsBase):
    """RoseTTAFold3 engine settings (rc-foundry)."""

    engine: Literal["rf3"] = "rf3"
    checkpoint_path: Path | None = Field(
        default=None,
        description=(
            "RF3 parameters, for example rf3_foundry_01_24_latest_remapped.ckpt (training cutoff 2024-01)."
        ),
        examples=["/path/to/weights/rf3/rf3_foundry_01_24_latest_remapped.ckpt"],
    )
    diffusion_samples: int = Field(
        default=5, ge=1, description="Structures per seed (RF3 diffusion_batch_size)."
    )
    n_recycles: int = Field(default=10, ge=1, description="Trunk recycles (RF3 default 10).")
    num_steps: int = Field(
        default=50, ge=1, description="Diffusion steps (RF3 inference default 50; 200 is the training standard)."
    )
    early_stopping_plddt_threshold: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description=(
            "Skip examples whose first-recycle mean pLDDT is below this value. Unset disables early "
            "stopping; early-stopped examples produce no structure and count as missing members."
        ),
    )
    triangle_attention_backend: Literal["auto", "vanilla", "sdpa"] = Field(
        default="auto", description="RF3 triangle attention backend."
    )
    dense_attention_backend: Literal["auto", "vanilla", "sdpa"] = Field(
        default="auto", description="RF3 dense attention backend."
    )
    extra_overrides: list[str] = Field(
        default_factory=list,
        description="Advanced: additional `rf3 fold` Hydra overrides (key=value), applied last.",
    )

    @field_validator("extra_overrides")
    @classmethod
    def _owned(cls, value: list[str]) -> list[str]:
        for item in value:
            if "=" not in item:
                raise ValueError(f"extra_overrides entries must be Hydra key=value overrides: {item!r}")
        return reject_owned_options(value, _OWNED_OVERRIDES)

    def samples_per_seed(self) -> int:
        """Structures per seed."""
        return self.diffusion_samples

    def assets(self) -> tuple[EngineAsset, ...]:
        """The checkpoint."""
        assert self.checkpoint_path is not None
        return (EngineAsset("checkpoint", self.checkpoint_path, self.checkpoint_sha256),)


def _hydra_value(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


class RF3Engine(BaseEngine):
    """Adapter for rc-foundry 1.0.0 (RoseTTAFold3)."""

    engine_id = "rf3"
    distribution = "rc-foundry"
    supported_versions = frozenset({"1.0.0"})

    def __init__(self, settings: RF3Settings, assets: dict[str, Path], digests: dict[str, str]):
        """Bind settings to the verified, staged checkpoint.

        Args:
            settings: Engine settings.
            assets: Verified asset paths (``checkpoint``).
            digests: Verified asset digests.
        """
        super().__init__(assets, digests)
        self.settings = settings
        self.require_msas = False

    def capabilities(self) -> EngineCapabilities:
        """No pocket constraint; pairing through header TaxIDs; one seed per process."""
        return EngineCapabilities(pocket_constraint=False, paired_msa=True, seeds_per_invocation=1,
                                  templates=True, template_variant="identical")

    # ------------------------------------------------------------------ inputs
    def _paired_a3ms(self, request: ComplexRequest, root: Path) -> dict[int, Path]:
        """Derived per-entity A3Ms carrying ColabFold's pairing as RF3 TaxIDs."""
        paired: dict[int, list[tuple[str, str]]] = {}
        unpaired: dict[int, list[tuple[str, str]]] = {}
        sources: dict[int, dict[str, str | None]] = {}
        for index, chain in enumerate(request.chains):
            if chain.unpaired_msa is None or chain.paired_msa is None:
                return {}
            unpaired[index] = read_a3m_records(self.stage_alignment(
                chain.unpaired_msa, chain.unpaired_msa_sha256, root, "unpaired", "unpaired.a3m"))
            paired[index] = read_a3m_records(self.stage_alignment(
                chain.paired_msa, chain.paired_msa_sha256, root, "paired", "paired.a3m"))
            sources[index] = {"unpaired_sha256": chain.unpaired_msa_sha256, "paired_sha256": chain.paired_msa_sha256}
        if len({len(rows) for rows in paired.values()}) > 1:
            raise EngineError(
                "Paired MSAs of the entities have different row counts; rows would pair the wrong partners"
            )
        written: dict[int, Path] = {}
        for index, chain in enumerate(request.chains):
            query = chain.sequence
            lines = [">query", query]
            kept = 0
            for row, (_, sequence) in enumerate(paired[index][1:], start=1):
                if sequence.replace("-", "") == "":
                    continue
                lines += [f">paired_{row} TaxID={PAIRED_TAXID_OFFSET + row}", sequence]
                kept += 1
            for header, sequence in unpaired[index][1:]:
                lines += [f">{header.split('TaxID=')[0].rstrip()}", sequence]
            data = ("\n".join(lines) + "\n").encode("ascii")
            written[index] = self.write_derived_msa(
                root, "paired_annotated.a3m", data,
                {"format": "rf3_taxid_annotated_a3m", "paired_rows": kept,
                 "unpaired_rows": len(unpaired[index]) - 1, **sources[index]},
            )
        return written

    def write_inputs(self, requests: list[ComplexRequest], directory: Path) -> Path:
        """Write one JSON list with an example per request."""
        directory.mkdir(parents=True, exist_ok=True)
        msa_root = directory / "msas"
        examples: list[dict[str, Any]] = []
        self.require_msas = bool(requests) and all(
            request.use_msas and all(chain.unpaired_msa is not None for chain in request.chains)
            for request in requests
        )
        for request in requests:
            heteromer = len(request.chains) > 1
            derived = self._paired_a3ms(request, msa_root) if request.use_msas and heteromer else {}
            if request.use_msas and heteromer and not derived:
                self.note_unsupported(
                    "cross-chain MSA pairing: no paired MSA for every entity; RF3 pairs by header TaxIDs, which "
                    "ColabFold alignments do not carry, so entities are aligned unpaired"
                )
            components: list[dict[str, Any]] = []
            templated: list[str] = []
            for index, chain in enumerate(request.chains):
                msa: Path | None = None
                if request.use_msas and chain.unpaired_msa is not None:
                    msa = derived.get(index) or self.stage_alignment(
                        chain.unpaired_msa, chain.unpaired_msa_sha256, msa_root, "unpaired", "unpaired.a3m")
                template = self._template(chain, directory / TEMPLATE_DIRECTORY)
                for chain_id in chain.chain_ids:
                    component: dict[str, Any]
                    if template is not None:
                        # The normalized structure is this chain's input: its entity sequence is the
                        # declared sequence; unresolved residues are added without coordinates.
                        component = {"path": str(template), "chain_id": chain_id,
                                     "custom_parse_kwargs": {"add_missing_atoms": True}}
                        if msa is not None:
                            component["msa_paths"] = {chain_id: str(msa)}
                        templated.append(chain_id)
                    else:
                        component = {"seq": chain.sequence, "chain_id": chain_id}
                        if msa is not None:
                            component["msa_path"] = str(msa)
                    components.append(component)
            components.append({"smiles": request.microstate.smiles, "chain_id": request.ligand_chain})
            if request.pocket:
                self.note_unsupported(
                    "pocket constraint: the RF3 inference API accepts none; ligand placement is unconditioned"
                )
            example: dict[str, Any] = {"name": request.query_id, "components": components}
            if templated:
                example["template_selection"] = templated
            examples.append(example)
        path = directory / INPUTS_FILE
        path.write_text(json.dumps(examples, indent=2), encoding="utf-8")
        return path

    def _template(self, chain: Any, root: Path) -> Path | None:
        """Staged template of one entity: RF3 conditions a chain on one input structure."""
        if not chain.templates:
            return None
        if len(chain.templates) > 1:
            self.note_unsupported(
                f"additional templates for chain {','.join(chain.chain_ids)}: RF3 templates a chain from one "
                "input structure, so only the first configured template is used"
            )
        if any(template.force for template in chain.templates):
            self.note_unsupported("template force: RF3 has no template steering potential")
        return self.stage_template(chain.templates[0], root)

    # ------------------------------------------------------------------ execution
    def overrides(self, inputs: Path, output_dir: Path, seed: int) -> list[str]:
        """Hydra overrides of one seed's invocation."""
        settings = self.settings
        values: dict[str, Any] = {
            "inputs": inputs,
            "out_dir": output_dir,
            "ckpt_path": self.assets["checkpoint"],
            "seed": seed,
            "diffusion_batch_size": settings.diffusion_samples,
            "n_recycles": settings.n_recycles,
            "num_steps": settings.num_steps,
            "early_stopping_plddt_threshold": settings.early_stopping_plddt_threshold,
            "dump_predictions": True,
            "dump_trajectories": False,
            "compress_outputs": False,
            "skip_existing": False,
            "triangle_attention_backend": settings.triangle_attention_backend,
            "dense_attention_backend": settings.dense_attention_backend,
        }
        if self.require_msas:
            # Fail loudly if a supplied alignment was not loaded for any protein chain.
            values["raise_if_missing_msa_for_protein_of_length_n"] = 1
        return [f"{key}={_hydra_value(value)}" for key, value in values.items()] + list(settings.extra_overrides)

    def invocations(self, environment: PackedEnvironment, inputs: Path, output_dir: Path) -> list[EngineInvocation]:
        """One ``rf3 fold`` process per seed over all examples."""
        executable = self.executable(environment, "rf3")
        result = []
        for seed in self.settings.seeds:
            out = output_dir / f"seed-{seed}"
            result.append(EngineInvocation(f"seed-{seed}", [str(executable), "fold", *self.overrides(inputs, out, seed)],
                                           out, {"seed": seed}))
        return result

    def environment_variables(self, work_dir: Path) -> dict[str, str]:
        """Private checkpoint search path, the pack's bundled CCD and full Hydra errors.

        atomworks reads the Chemical Component Dictionary from ``CCD_MIRROR_PATH``
        when set and otherwise from the snapshot bundled with biotite in the pack.
        The mirror variable is cleared so an inherited user setting cannot change
        the dictionary; the pack digest then identifies the CCD that was used.
        """
        checkpoints = work_dir / "foundry_checkpoints"
        checkpoints.mkdir(parents=True, exist_ok=True)
        return {
            "FOUNDRY_CHECKPOINT_DIRS": str(checkpoints),
            "HYDRA_FULL_ERROR": "1",
            "CCD_MIRROR_PATH": "",
            "ALLOW_BIOTITE_CCD": "1",
        }

    def parse(self, output_dir: Path, requests: list[ComplexRequest]) -> list[RawPrediction]:
        """Collect ``seed-<s>/<q>/seed-<s>_sample-<i>/<q>_seed-<s>_sample-<i>_model.cif``."""
        predictions: list[RawPrediction] = []
        for seed in self.settings.seeds:
            for request in requests:
                example = output_dir / f"seed-{seed}" / request.query_id
                for index in range(self.settings.diffusion_samples):
                    name = f"{request.query_id}_seed-{seed}_sample-{index}"
                    directory = example / f"seed-{seed}_sample-{index}"
                    structure = directory / f"{name}_model.cif"
                    if not structure.is_file():
                        continue
                    confidence = read_confidence(directory / f"{name}_summary_confidences.json")
                    predictions.append(ranked_prediction(request.query_id, seed, index + 1, structure, confidence,
                                                         RANKING_METRIC))
        return predictions

    def expected_members(self, requests: list[ComplexRequest]) -> set[tuple[str, int, int]]:
        """Every (query id, seed, sample) the settings require."""
        return {
            (request.query_id, seed, sample)
            for request in requests
            for seed in self.settings.seeds
            for sample in range(1, self.settings.diffusion_samples + 1)
        }

    def provenance(self) -> dict[str, Any]:
        """Settings, checkpoint and alignment identities used for the predictions."""
        settings = self.settings
        return {
            "engine": self.engine_id,
            "model": "RoseTTAFold3",
            "checkpoint_sha256": self.digests["checkpoint"],
            "assets": self.asset_provenance(),
            "seeds": list(settings.seeds),
            "diffusion_samples": settings.diffusion_samples,
            "sample_meaning": "generation index within the seed (RF3 sample_idx + 1)",
            "n_recycles": settings.n_recycles,
            "num_steps": settings.num_steps,
            "early_stopping_plddt_threshold": settings.early_stopping_plddt_threshold,
            "msa_presence_enforced": self.require_msas,
            "capabilities": vars(self.capabilities()),
            "unsupported_inputs": list(self.unsupported_inputs),
            "staged_msas": self.staged_msa_provenance(),
            "derived_msas": list(self.derived_msas),
            "templates": list(self.staged_templates),
            "extra_overrides": list(settings.extra_overrides),
        }
