"""Your first test: project_config.yml loads with the course's ProjectConfig for dev.

`ci.yml` runs every test under tests/ on each pull request and each push to main; add yours here.
"""

from pathlib import Path

from arxiv_curator.config import ProjectConfig

PROJECT_CONFIG = Path(__file__).resolve().parents[1] / "project_config.yml"


def test_project_config_loads_for_dev() -> None:
    """Load the provisioned settings without requiring optional lecture resources."""
    cfg = ProjectConfig.from_yaml(str(PROJECT_CONFIG), "dev")

    assert cfg.full_volume_path == "llmops_dev.steven.arxiv_files"
    assert cfg.warehouse_id == "fd4639f83ff71fb7"


def test_the_agent_is_told_to_check_each_part_of_a_condition_and_add_nothing() -> None:
    """The two rules added after the human review of the first dev run."""
    from vehicle_rules.config import load_config

    prompt = load_config(str(PROJECT_CONFIG)).system_prompt
    assert "check each part on its own" in prompt
    assert "add nothing from general knowledge" in prompt
