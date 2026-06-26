"""I6 — settings. RED first."""

from src.config import Settings


def test_effective_target_uses_full_target_by_default():
    settings = Settings(demo_mode=False, target_products=10000, demo_target=50)
    assert settings.effective_target == 10000


def test_effective_target_uses_demo_target_in_demo_mode():
    settings = Settings(demo_mode=True, target_products=10000, demo_target=50)
    assert settings.effective_target == 50


def test_mock_flags_default_to_true_for_offline_safety():
    # _env_file=None => ignore any ambient .env so we test the code defaults.
    settings = Settings(_env_file=None)
    assert settings.mock_llm is True
    assert settings.mock_crm is True
