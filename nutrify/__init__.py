"""Laptop-safe application foundation for Nutrify."""

__all__ = ["MealAnalysisPipeline"]


def __getattr__(name: str):
    if name == "MealAnalysisPipeline":
        from .pipeline import MealAnalysisPipeline

        return MealAnalysisPipeline
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
