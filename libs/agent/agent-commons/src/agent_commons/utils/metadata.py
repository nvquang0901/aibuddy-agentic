"""
Safe metadata access utilities.

Provides type-safe access to metadata dictionaries, avoiding common
issues with unsafe .get() calls and type mismatches.
"""

from typing import Any, Dict, List, Optional, Type, TypeVar, Union
import structlog

logger = structlog.get_logger(__name__)

T = TypeVar("T")


def safe_get(
    metadata: Optional[Dict[str, Any]],
    key: str,
    default: T = None,
    expected_type: Optional[Type[T]] = None,
) -> T:
    """Safely get a value from metadata with optional type checking.

    This function provides safe access to metadata dictionaries,
    handling None metadata and type mismatches gracefully.

    Args:
        metadata: The metadata dict (may be None)
        key: Key to look up
        default: Default value if key not found or wrong type
        expected_type: Expected type for validation (optional)

    Returns:
        Value if found and correct type, otherwise default

    Example:
        >>> metadata = {"class_num": 5, "name": "test"}
        >>> safe_get(metadata, "class_num", 0, int)
        5
        >>> safe_get(metadata, "missing", "default", str)
        'default'
        >>> safe_get(None, "any", "default")
        'default'
    """
    if metadata is None:
        return default

    value = metadata.get(key)

    # Key not found
    if value is None:
        return default

    # Type checking if expected_type is specified
    if expected_type is not None:
        if not isinstance(value, expected_type):
            logger.warning(
                "metadata_type_mismatch",
                key=key,
                expected=expected_type.__name__,
                actual=type(value).__name__,
            )
            return default

    return value


def safe_get_int(
    metadata: Optional[Dict[str, Any]],
    key: str,
    default: int = 0,
    min_value: Optional[int] = None,
    max_value: Optional[int] = None,
) -> int:
    """Safely get an integer from metadata with optional range validation.

    Args:
        metadata: The metadata dict (may be None)
        key: Key to look up
        default: Default value if key not found or invalid
        min_value: Optional minimum value (inclusive)
        max_value: Optional maximum value (inclusive)

    Returns:
        Integer value if valid, otherwise default

    Example:
        >>> safe_get_int({"grade": 5}, "grade", 12, min_value=1, max_value=12)
        5
        >>> safe_get_int({"grade": 15}, "grade", 12, min_value=1, max_value=12)
        12  # Returns default because 15 > 12
    """
    value = safe_get(metadata, key, default, int)

    # Range validation
    if min_value is not None and value < min_value:
        logger.warning(
            "metadata_int_below_min",
            key=key,
            value=value,
            min_value=min_value,
        )
        return default

    if max_value is not None and value > max_value:
        logger.warning(
            "metadata_int_above_max",
            key=key,
            value=value,
            max_value=max_value,
        )
        return default

    return value


def safe_get_str(
    metadata: Optional[Dict[str, Any]],
    key: str,
    default: str = "",
    max_length: Optional[int] = None,
    allowed_values: Optional[List[str]] = None,
) -> str:
    """Safely get a string from metadata with optional validation.

    Args:
        metadata: The metadata dict (may be None)
        key: Key to look up
        default: Default value if key not found or invalid
        max_length: Optional maximum string length
        allowed_values: Optional list of allowed values

    Returns:
        String value if valid, otherwise default

    Example:
        >>> safe_get_str({"status": "active"}, "status", "unknown",
        ...              allowed_values=["active", "inactive"])
        'active'
    """
    value = safe_get(metadata, key, default, str)

    # Length validation
    if max_length is not None and len(value) > max_length:
        logger.warning(
            "metadata_str_too_long",
            key=key,
            length=len(value),
            max_length=max_length,
        )
        return default

    # Allowed values validation
    if allowed_values is not None and value not in allowed_values:
        logger.warning(
            "metadata_str_not_allowed",
            key=key,
            value=value,
            allowed=allowed_values,
        )
        return default

    return value


def safe_get_bool(
    metadata: Optional[Dict[str, Any]],
    key: str,
    default: bool = False,
) -> bool:
    """Safely get a boolean from metadata.

    Handles various truthy/falsy representations:
    - True: True, "true", "yes", "1", 1
    - False: False, "false", "no", "0", 0

    Args:
        metadata: The metadata dict (may be None)
        key: Key to look up
        default: Default value if key not found or invalid

    Returns:
        Boolean value

    Example:
        >>> safe_get_bool({"enabled": "true"}, "enabled", False)
        True
        >>> safe_get_bool({"enabled": 1}, "enabled", False)
        True
    """
    if metadata is None:
        return default

    value = metadata.get(key)

    if value is None:
        return default

    if isinstance(value, bool):
        return value

    if isinstance(value, str):
        if value.lower() in ("true", "yes", "1"):
            return True
        if value.lower() in ("false", "no", "0"):
            return False
        logger.warning(
            "metadata_bool_invalid",
            key=key,
            value=value,
        )
        return default

    if isinstance(value, (int, float)):
        return bool(value)

    return default


def safe_get_list(
    metadata: Optional[Dict[str, Any]],
    key: str,
    default: Optional[List[Any]] = None,
    item_type: Optional[Type] = None,
) -> List[Any]:
    """Safely get a list from metadata with optional item type validation.

    Args:
        metadata: The metadata dict (may be None)
        key: Key to look up
        default: Default value if key not found or invalid
        item_type: Optional expected type for list items

    Returns:
        List if valid, otherwise default

    Example:
        >>> safe_get_list({"tags": ["a", "b"]}, "tags", [])
        ['a', 'b']
        >>> safe_get_list({"tags": ["a", 1]}, "tags", [], item_type=str)
        ['a']  # Filters out non-string items
    """
    if default is None:
        default = []

    value = safe_get(metadata, key, default, list)

    # Filter by item type if specified
    if item_type is not None and value:
        filtered = [item for item in value if isinstance(item, item_type)]
        if len(filtered) < len(value):
            logger.warning(
                "metadata_list_items_filtered",
                key=key,
                original_count=len(value),
                filtered_count=len(filtered),
                expected_type=item_type.__name__,
            )
        return filtered

    return value


def safe_get_dict(
    metadata: Optional[Dict[str, Any]],
    key: str,
    default: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Safely get a nested dictionary from metadata.

    Args:
        metadata: The metadata dict (may be None)
        key: Key to look up
        default: Default value if key not found or invalid

    Returns:
        Dict if valid, otherwise default

    Example:
        >>> safe_get_dict({"config": {"a": 1}}, "config", {})
        {'a': 1}
    """
    if default is None:
        default = {}

    return safe_get(metadata, key, default, dict)


def extract_grade(
    metadata: Optional[Dict[str, Any]],
    fallback_grade: Optional[int] = None,
    default: int = 12,
) -> int:
    """Extract grade from metadata with multiple key support.

    Checks common keys: class_num, grade, class_number, grade_level

    Args:
        metadata: The metadata dict (may be None)
        fallback_grade: Optional fallback grade from request
        default: Default grade if not found (1-12)

    Returns:
        Valid grade between 1-12

    Example:
        >>> extract_grade({"class_num": 5}, None, 12)
        5
        >>> extract_grade({}, 7, 12)
        7
        >>> extract_grade({}, None, 12)
        12
    """
    # Common keys for grade
    grade_keys = ["class_num", "grade", "class_number", "grade_level"]

    for key in grade_keys:
        grade = safe_get_int(metadata, key, 0, min_value=1, max_value=12)
        if grade > 0:
            return grade

    # Try fallback
    if fallback_grade is not None and 1 <= fallback_grade <= 12:
        return fallback_grade

    return default


def merge_metadata(
    *metadata_dicts: Optional[Dict[str, Any]],
) -> Dict[str, Any]:
    """Merge multiple metadata dictionaries.

    Later dictionaries override earlier ones.

    Args:
        *metadata_dicts: Variable number of metadata dictionaries

    Returns:
        Merged metadata dictionary

    Example:
        >>> merge_metadata({"a": 1}, {"b": 2}, {"a": 3})
        {'a': 3, 'b': 2}
    """
    result: Dict[str, Any] = {}
    for metadata in metadata_dicts:
        if metadata is not None:
            result.update(metadata)
    return result
