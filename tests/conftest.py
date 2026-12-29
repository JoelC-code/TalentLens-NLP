"""Allow add-on tests to run without the parent TalentLens repository."""

import importlib
import importlib.util
from pathlib import Path
import sys
import types

try:
    importlib.import_module("app.extraction.schema")
except ImportError:
    extraction_package = types.ModuleType("app.extraction")
    extraction_package.__path__ = []
    sys.modules["app.extraction"] = extraction_package

    fixture_path = Path(__file__).parent / "fixtures" / "schema.py"
    schema_spec = importlib.util.spec_from_file_location(
        "app.extraction.schema", fixture_path
    )
    schema_module = importlib.util.module_from_spec(schema_spec)
    sys.modules["app.extraction.schema"] = schema_module
    schema_spec.loader.exec_module(schema_module)

try:
    importlib.import_module("app.services.llm")
except ImportError:
    llm_module = types.ModuleType("app.services.llm")

    def _missing_gemini_helper(*args, **kwargs):
        raise RuntimeError(
            "Gemini helper was not installed in this standalone test environment. "
            "Tests should mock ask_gemini before using it."
        )

    llm_module.ask_gemini = _missing_gemini_helper
    sys.modules["app.services.llm"] = llm_module
