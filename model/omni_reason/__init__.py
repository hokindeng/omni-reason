"""Omni-Reason component model and reusable video inference pipeline."""

__all__ = ["OmniReasonPipeline", "OmniReasonOutput", "OmniReasonTransformer",
           "OmniReasonVAE", "OmniReasonConnectors", "OmniReasonScheduler"]

def __getattr__(name):
    if name in {"ModelMixin", "SchedulerMixin"}:
        import diffusers
        value = getattr(diffusers, name)
    elif name in {"OmniReasonPipeline", "OmniReasonOutput"}:
        from . import pipeline
        value = getattr(pipeline, name)
    elif name in __all__:
        from . import components
        value = getattr(components, name)
    else:
        raise AttributeError(name)
    globals()[name] = value
    return value
