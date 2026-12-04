"""Tool plugins for caddforge-fold."""

from __future__ import annotations

from caddforge.core import ArtifactKind, InputPort, OutputPort, ToolPlugin

from .colabfold import ColabFoldSearchConfig, ColabFoldSearchWorkflow
from .databases import DatabasesConfig, DatabasesWorkflow
from .predict import PredictConfig, PredictWorkflow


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
