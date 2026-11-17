"""Reviewed, sealed qualification independent of candidate inference.

Libraries do not run inference. Use the CLI on the authorized remote worker for
data validation/scoring; report viewing and human annotation are offline.
"""

from .records import canonical_hash, file_hash, load_spec
from .workflow import seal, validate_manifest
from .evaluator import evaluate

__all__ = ["canonical_hash", "file_hash", "load_spec", "seal", "validate_manifest", "evaluate"]
