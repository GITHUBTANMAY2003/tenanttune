import pytest

from tenanttune.registry import Tenant
from tenanttune.templates import build_messages
from tenanttune.training.dataset import to_prompt_completion


@pytest.fixture
def tenant():
    return Tenant(
        tenant_id="bank_01",
        name="SafeBank",
        task_type="classify",
        task_config={"labels": ["a", "b"], "instructions": "Be brief."},
        status="registered",
        adapter_path=None,
        metrics={},
    )


def test_prompt_equals_serving_prompt(tenant):
    item = to_prompt_completion([{"input": "hi", "output": "a"}], tenant)[0]
    assert item["prompt"] == build_messages(tenant.task_type, tenant.task_config, "hi")
    assert item["completion"] == [{"role": "assistant", "content": "a"}]
