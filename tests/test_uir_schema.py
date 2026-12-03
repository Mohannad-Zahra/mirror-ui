"""
Validation tests for the frozen UIR v1.0.0 JSON Schema (ISSUE-001).
"""

import copy
import json
from pathlib import Path

import pytest
from jsonschema import Draft202012Validator, ValidationError

from configs.config import UI_TYPE_VOCABULARY


REPO_ROOT = Path(__file__).resolve().parent.parent
SCHEMA_PATH = REPO_ROOT / "docs" / "schemas" / "ui_tree.schema.json"
LOGIN_EXAMPLE_PATH = REPO_ROOT / "docs" / "schemas" / "examples" / "login_form" / "ui_tree.json"


@pytest.fixture(scope="module")
def uir_schema():
    with SCHEMA_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def login_example():
    with LOGIN_EXAMPLE_PATH.open("r", encoding="utf-8") as f:
        return json.load(f)


def test_schema_is_valid_draft_2020_12(uir_schema):
    Draft202012Validator.check_schema(uir_schema)


def test_login_form_example_validates(uir_schema, login_example):
    validator = Draft202012Validator(uir_schema)
    errors = list(validator.iter_errors(login_example))
    assert errors == [], f"Unexpected schema errors: {errors}"


def test_vocabulary_synced_with_config(uir_schema):
    schema_vocab = uir_schema["$defs"]["UIType"]["enum"]
    assert len(schema_vocab) == 26
    assert schema_vocab == UI_TYPE_VOCABULARY


@pytest.mark.parametrize(
    "mutator",
    [
        lambda d: d.__setitem__("schema_version", "2.0.0"),
        lambda d: d.__setitem__("modality", "figma"),
        lambda d: d.__setitem__("extra_top_field", True),
        lambda d: d["image_dimensions"].__setitem__("width", 0),
        lambda d: d["image_dimensions"].__setitem__("height", 900.5),
        lambda d: d["root"].__setitem__("parent_id", "non_null_parent"),
        lambda d: d["root"].__setitem__("type", "carousel"),
        lambda d: d["root"]["bounds"].__setitem__("x", -1),
        lambda d: d["root"]["bounds"].__setitem__("w", 0),
        lambda d: d["root"].__setitem__("direction", "diagonal"),
        lambda d: d["root"].__setitem__("gap", "xl"),
        lambda d: d["root"].__setitem__("align", "baseline"),
        lambda d: d["root"].__setitem__("justify", "around"),
        lambda d: d["root"].pop("style_hints"),
        lambda d: d["root"]["children"][0].__setitem__("parent_id", None),
        lambda d: d["root"]["children"][0].__setitem__(
            "repeated_pattern",
            {
                "is_repeated": True,
                "instance_count": 1,
                "suggested_component_name": "BadCard",
                "variable_props": [],
            },
        ),
        lambda d: d["root"]["children"][0].__setitem__(
            "repeated_pattern",
            {
                "is_repeated": False,
                "instance_count": 2,
                "suggested_component_name": None,
                "variable_props": [],
            },
        ),
    ],
)
def test_invalid_uir_documents_rejected(uir_schema, login_example, mutator):
    invalid_doc = copy.deepcopy(login_example)
    mutator(invalid_doc)
    validator = Draft202012Validator(uir_schema)
    with pytest.raises(ValidationError):
        validator.validate(invalid_doc)
