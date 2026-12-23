"""Spanish RAG reliability study (PRE-RAG-001): corpora, retrieval, stages and analysis.

The package is generic for any Spanish RAG assistant; the study fixes its inputs in a TOML file.
"""

COMMANDS = (
    "prepare",
    "batching",
    "generate",
    "sample",
    "judge",
    "consistency",
    "sheet",
    "label",
    "analyze",
)
