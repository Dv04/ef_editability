"""Thin wrapper around unified-model-editing for ROME/MEMIT edits.

The implementation falls back to no-op edits if the dependency is missing so
the rest of the EF pipeline can be developed/tested without the heavy editor.
"""

from __future__ import annotations

import importlib
import logging
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from .triple_extraction import FactTriple

LOGGER = logging.getLogger(__name__)


@dataclass
class EditStats:
    success: bool
    algo_name: str
    edit_efficacy: Optional[float] = None
    edit_specificity: Optional[float] = None
    raw: Optional[Dict[str, Any]] = None


def _maybe_import_unified_editing(root: str):
    root_path = Path(root).expanduser().resolve()
    if not root_path.exists():
        LOGGER.warning("Unified-model-editing root %s not found.", root_path)
        return None
    if str(root_path) not in sys.path:
        sys.path.append(str(root_path))
    try:
        return importlib.import_module("unified_model_editing.unified_main")
    except ImportError as exc:
        LOGGER.warning("Failed to import unified-model-editing (%s)", exc)
        return None


def _noop_response(algo: str, reason: str):
    LOGGER.warning("Returning no-op edit for %s: %s", algo, reason)
    return EditStats(success=False, algo_name=algo, raw={"reason": reason})


def apply_rome_edit(model, tokenizer, triple: FactTriple, config: Dict[str, Any]) -> Tuple[Any, EditStats]:
    """Apply a single ROME edit. Falls back to no-op if dependencies missing."""

    unified_root = config.get("unified_editing_root", "external/unified-model-editing")
    module = _maybe_import_unified_editing(unified_root)
    if module is None:
        return model, _noop_response("ROME", "missing unified-model-editing")

    # TODO: Wire up real call into unified-model-editing. For now, emit stub.
    return model, _noop_response("ROME", "integration not yet implemented")


def apply_memit_edits(model, tokenizer, triples: List[FactTriple], config: Dict[str, Any]) -> Tuple[Any, EditStats]:
    """Apply MEMIT edits. Currently stubbed."""

    unified_root = config.get("unified_editing_root", "external/unified-model-editing")
    module = _maybe_import_unified_editing(unified_root)
    if module is None:
        return model, _noop_response("MEMIT", "missing unified-model-editing")

    return model, _noop_response("MEMIT", "integration not yet implemented")
