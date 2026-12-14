"""Tool plugins for caddforge-fold."""

from __future__ import annotations

from caddforge.core import ArtifactKind, InputPort, OutputPort, ToolPlugin
from caddforge.core.job_resume import ToolResumeSpec

from .cofoldia import CofoldiaConfig, CofoldiaWorkflow, resume_inspect
from .colabfold import ColabFoldSearchConfig, ColabFoldSearchWorkflow
from .databases import DatabasesConfig, DatabasesWorkflow
from .predict import PredictConfig, PredictWorkflow


def _cofoldia_resume_inspect(job, config):
    return resume_inspect(job, config)


class CofoldiaTool(ToolPlugin):
    """Cofold one receptor with a ligand library, cluster, dock with GNINA and cluster again."""

    section = "fold"
    name = "cofoldia"
    config_cls = CofoldiaConfig
    workflow_cls = CofoldiaWorkflow
    input_ports = (
        InputPort(
            "ligands",
            ArtifactKind.MOLECULE_COLLECTION,
            "ligands_path",
            description="Prepared ligand SDF; each record is one authoritative microstate.",
        ),
    )
    output_ports = (
        OutputPort("hypotheses", ArtifactKind.POSE_MANIFEST, "hypotheses",
                   description="Final hypotheses (cluster #3 representatives after minimization, else cluster #2 "
                               "representatives) with lineage and QC."),
        OutputPort("minimized_hypotheses", ArtifactKind.POSE_MANIFEST, "minimized_hypotheses", required=False,
                   description="Every cluster-#2 hypothesis with its minimization outcome and cluster-#3 assignment."),
        OutputPort("microstates", ArtifactKind.TABULAR_SCORES, "microstates"),
        OutputPort("complexes", ArtifactKind.PROTEIN_STRUCTURE, "hypotheses", path_collection_column="receptor_file"),
        OutputPort("proteins", ArtifactKind.PROTEIN_STRUCTURE, "hypotheses", path_collection_column="receptor_file"),
        OutputPort("complex_structures", ArtifactKind.COMPLEX_STRUCTURE, "hypotheses",
                   path_collection_column="complex_file"),
        OutputPort("minimized_complex_structures", ArtifactKind.COMPLEX_STRUCTURE, "hypotheses",
                   path_collection_column="minimized_complex_file"),
        OutputPort("ligands", ArtifactKind.POSE_COLLECTION, "hypotheses", path_collection_column="pose_file"),
        OutputPort("minimized_complexes", ArtifactKind.PROTEIN_STRUCTURE, "hypotheses",
                   path_collection_column="minimized_complex_file",
                   description="Minimized complexes of the hypotheses whose minimization produced structures."),
        OutputPort("minimized_ligands", ArtifactKind.POSE_COLLECTION, "hypotheses",
                   path_collection_column="minimized_pose_file"),
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
    )
    resume_spec = ToolResumeSpec(_cofoldia_resume_inspect, lambda job, config: config, coordinator_only=True)


class ColabFoldSearchTool(ToolPlugin):
    """Per-chain MSAs (paired for heteromers) from local ColabFold databases, cached."""

    section = "fold"
    name = "colabfold-search"
    config_cls = ColabFoldSearchConfig
    workflow_cls = ColabFoldSearchWorkflow
    input_ports = ()
    output_ports = (
        OutputPort("msa_manifest", ArtifactKind.FILE, "msa_manifest",
                   description="msa_manifest.json: per query and chain the unpaired/paired A3M files."),
        OutputPort("msas_dir", ArtifactKind.DIRECTORY, "msas_dir"),
    )


class DatabasesTool(ToolPlugin):
    """Download, verify, install and activate search databases and model parameters."""

    section = "fold"
    name = "databases"
    config_cls = DatabasesConfig
    workflow_cls = DatabasesWorkflow
    input_ports = ()
    output_ports = (
        OutputPort("active_databases", ArtifactKind.FILE, "active_databases",
                   description="active.json naming the active version of each database."),
        OutputPort("install_report", ArtifactKind.FILE, "install_report"),
    )


class PredictTool(ToolPlugin):
    """Cofold one receptor with every microstate of a prepared ligand library."""

    section = "fold"
    name = "predict"
    config_cls = PredictConfig
    workflow_cls = PredictWorkflow
    input_ports = (
        InputPort(
            "ligands",
            ArtifactKind.MOLECULE_COLLECTION,
            "ligands_path",
            description="Prepared ligand SDF; each record is one authoritative microstate.",
        ),
        InputPort(
            "msa_manifest",
            ArtifactKind.FILE,
            "msa_manifest_path",
            description="msa_manifest.json from fold/colabfold-search (MSAs per chain).",
        ),
    )
    output_ports = (
        OutputPort(
            "pose_manifest",
            ArtifactKind.POSE_MANIFEST,
            "usable_pose_manifest",
            description="Versioned manifest of non-fatal poses with paired receptor/complex files.",
        ),
        OutputPort(
            "pose_audit",
            ArtifactKind.POSE_MANIFEST,
            "pose_manifest",
            description="All poses including fatal QC classes (audit).",
        ),
        OutputPort(
            "complexes",
            ArtifactKind.COMPLEX_STRUCTURE,
            "usable_pose_manifest",
            path_collection_column="complex_file",
            description="Predicted complexes (mmCIF); bind the manifest for paired use.",
        ),
        OutputPort(
            "proteins",
            ArtifactKind.PROTEIN_STRUCTURE,
            "usable_pose_manifest",
            path_collection_column="receptor_file",
        ),
        OutputPort(
            "ligands",
            ArtifactKind.POSE_COLLECTION,
            "usable_pose_manifest",
            path_collection_column="pose_file",
        ),
        OutputPort("microstates", ArtifactKind.TABULAR_SCORES, "microstates"),
        OutputPort("provenance", ArtifactKind.FILE, "provenance"),
        OutputPort("result_record", ArtifactKind.FILE, "result_record"),
        OutputPort("predictions_dir", ArtifactKind.DIRECTORY, "predictions_dir"),
    )
