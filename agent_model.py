"""MLflow model entry point: the agent, built from the project config it was logged with.

The config is the environment's section of project_config.yml, passed as `model_config` when the model is logged,
so a served model does not need the file.
"""

import mlflow
from mlflow.models import ModelConfig

from vehicle_rules.config import ProjectConfig
from vehicle_rules.serving import VehicleRulesResponsesAgent

config = ProjectConfig.model_validate(ModelConfig().to_dict())
mlflow.models.set_model(VehicleRulesResponsesAgent.from_config(config))
