"""Terraform must substitute variables in the manifests it applies.

`$${var.x}` is Terraform's escape for a literal `${var.x}`. reranker.tf used it, so
the InferenceService was sent with the namespace `${var.namespace_ml_infra}`.
"""

from pathlib import Path

import pytest

TERRAFORM_DIR = Path(__file__).parent.parent / "docs-agent-mcp" / "terraform"


@pytest.mark.unit
@pytest.mark.parametrize("tf", sorted(TERRAFORM_DIR.glob("*.tf")), ids=lambda p: p.name)
def test_variables_are_interpolated_not_escaped(tf):
    assert "$${var." not in tf.read_text()
