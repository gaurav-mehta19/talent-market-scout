import pytest

from talent_scout.application.container import build_application, validate_credentials
from talent_scout.application.service import ScoutService
from talent_scout.domain.errors import ConfigurationError
from talent_scout.infrastructure.llm.factory import SERVER_SIDE_FALLBACK_BETA, build_gateway
from tests.harness import make_settings

CREDENTIAL_VARIABLES = ("ANTHROPIC_API_KEY", "ADZUNA_APP_ID", "ADZUNA_APP_KEY")
CREDENTIALS = {"ANTHROPIC_API_KEY": "sk-test", "ADZUNA_APP_ID": "id", "ADZUNA_APP_KEY": "key"}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in CREDENTIAL_VARIABLES:
        monkeypatch.delenv(name, raising=False)


def test_gateway_orders_primary_then_fallback_model() -> None:
    settings = make_settings(**CREDENTIALS)

    gateway = build_gateway(settings, "low")

    assert gateway.model_names == ["claude-opus-5-5", "claude-sonnet-5-5"]


def test_primary_model_opts_into_server_side_refusal_fallbacks() -> None:
    gateway = build_gateway(make_settings(**CREDENTIALS), "medium")
    primary, fallback = (slot.chat_model for slot in gateway.slots)

    assert primary.betas == [SERVER_SIDE_FALLBACK_BETA]
    assert primary.model_kwargs == {"fallbacks": "default"}
    assert not fallback.betas
    assert primary.reasoning_effort == "medium"


def test_server_side_fallbacks_can_be_disabled() -> None:
    gateway = build_gateway(make_settings(server_side_fallbacks=False, **CREDENTIALS), "low")

    assert not gateway.slots[0].chat_model.betas


def test_missing_credentials_are_listed_together() -> None:
    with pytest.raises(ConfigurationError) as error:
        validate_credentials(make_settings(ADZUNA_APP_ID="id"))

    assert "ANTHROPIC_API_KEY" in str(error.value)
    assert "ADZUNA_APP_KEY" in str(error.value)
    assert "ADZUNA_APP_ID" not in str(error.value)


def test_application_wires_every_layer_without_network_calls() -> None:
    application = build_application(make_settings(**CREDENTIALS))
    try:
        assert isinstance(application.service, ScoutService)
        assert "analyse_batch" in application.graph.get_graph().nodes
    finally:
        application.close()
