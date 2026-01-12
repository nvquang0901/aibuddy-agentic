"""Agent-specific prompt factories.

Each factory extends BasePromptFactory and provides subject-specific
prompts, templates, and customization.
"""

from .ttnt import TTNTPromptFactory
from .vhnt import VHNTPromptFactory
from .block import BlockPromptFactory
from .htlt import HTLTPromptFactory
from .sd import SDPromptFactory

__all__ = [
    "TTNTPromptFactory",
    "VHNTPromptFactory",
    "BlockPromptFactory",
    "HTLTPromptFactory",
    "SDPromptFactory",
]


# Factory registry for easy lookup by subject code
FACTORY_REGISTRY = {
    "ttnt": TTNTPromptFactory,
    "vhnt": VHNTPromptFactory,
    "block": BlockPromptFactory,
    "htlt": HTLTPromptFactory,
    "sd": SDPromptFactory,
}


def get_factory(subject: str) -> type:
    """Get the prompt factory class for a subject.

    Args:
        subject: Subject code (ttnt, vhnt, block, htlt, sd)

    Returns:
        Factory class for the subject

    Raises:
        KeyError: If subject not found
    """
    subject_lower = subject.lower()
    if subject_lower not in FACTORY_REGISTRY:
        raise KeyError(
            f"Unknown subject: {subject}. "
            f"Available: {', '.join(FACTORY_REGISTRY.keys())}"
        )
    return FACTORY_REGISTRY[subject_lower]


def create_factory(subject: str, **kwargs):
    """Create a prompt factory instance for a subject.

    Args:
        subject: Subject code
        **kwargs: Arguments to pass to factory constructor

    Returns:
        Factory instance
    """
    factory_class = get_factory(subject)
    return factory_class(**kwargs)
