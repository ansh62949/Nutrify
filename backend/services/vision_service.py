"""Vision and Food Detection Service.
"""
from typing import Any
from nutrify.pipeline import MealAnalysisPipeline


class VisionService:
    def __init__(self):
        self.pipeline = MealAnalysisPipeline()

    def analyze(
        self,
        image: str,
        prompt: str = "Identify meal",
        mode: str = "mock",
        remote_url: str | None = None,
        plate_diameter_cm: float | None = None,
    ) -> Any:
        """Delegate analysis to the MealAnalysisPipeline using the correct signature.

        Args:
            image: Base64‑encoded image string or a URL (the pipeline will handle URL validation).
            prompt: Optional textual prompt for the model.
            mode: Adapter mode – one of the supported adapters ("mock", "remote", "vllm", "lisa").
            remote_url: Optional remote model endpoint. In the API layer this is now read from an environment
                variable, but the service keeps the parameter for backward compatibility.
            plate_diameter_cm: Optional plate diameter for portion estimation.
        """
        return self.pipeline.analyze(
            image=image,
            prompt=prompt,
            mode=mode,
            remote_url=remote_url,
            plate_diameter_cm=plate_diameter_cm,
        )
