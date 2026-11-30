"""The cookbook providers. Each module implements the `Provider` protocol in `base.py`.

A provider is imported only when a profile names it, so a run installs only its own
dependencies: `uv run --extra <the profile's extra>`.
"""

import importlib

from lib.models import ModelProfile

from .base import Provider

MODULES = {"fireworks": "fireworks", "tinker": "tinker"}


def get(profile: ModelProfile) -> Provider:
    if profile.provider not in MODULES:
        raise SystemExit(f"no provider module for {profile.provider!r}")
    module = importlib.import_module(f"providers.{MODULES[profile.provider]}")
    try:
        module.check_dependencies()
    except ImportError as error:
        raise SystemExit(
            f"model {profile.name!r} needs the {profile.provider} dependencies ({error.name} is missing): "
            f"run with `uv run --extra {profile.extra} ...`"
        ) from None
    return module
