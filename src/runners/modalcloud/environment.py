"""Harbor Modal sandboxes that a Modal Function starts for one run."""

from __future__ import annotations

import os
from pathlib import Path

from harbor.environments.modal import ModalEnvironment

RUN_TAG = "agentic-eval.run"


class ModalRunEnvironment(ModalEnvironment):
    """Put trial sandboxes in the run's app and tag them with the run identity.

    Harbor 0.24 preflight requires ~/.modal.toml or MODAL_TOKEN_ID. A Modal
    Function has neither: it authenticates with its own task identity. The tag
    lets cancel and cleanup find every sandbox that belongs to one run.
    """

    @classmethod
    def preflight(cls) -> None:
        if os.environ.get("MODAL_IS_REMOTE") == "1":
            return
        super().preflight()

    def __init__(self, *args, dockerfile: str | None = None, **kwargs):
        # A repository-relative Dockerfile replaces each task's image. Tasks written for
        # Apptainer name a .sif image that Modal cannot pull.
        self._dockerfile = Path(dockerfile).resolve() if dockerfile else None
        if self._dockerfile is not None:
            if not self._dockerfile.is_file():
                raise FileNotFoundError(self._dockerfile)
            config = kwargs["task_env_config"]
            kwargs["task_env_config"] = config.model_copy(update={"docker_image": None})
        if app_name := os.environ.get("EVAL_MODAL_APP"):
            kwargs["app_name"] = app_name
        if run_id := os.environ.get("EVAL_RUN_ID"):
            kwargs["labels"] = {**(kwargs.get("labels") or {}), RUN_TAG: run_id}
        super().__init__(*args, **kwargs)

    @property
    def _environment_definition_path(self) -> Path:
        return self._dockerfile or super()._environment_definition_path
