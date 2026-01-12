"""Output schema validation using JSON Schema and Pydantic."""

import json
import time
from typing import Any, Callable, Dict, List, Optional, Type, Union

import structlog
from pydantic import BaseModel, Field, ValidationError

from guardrails.models import (
    SchemaValidationError,
    SchemaValidationResult,
)

logger = structlog.get_logger(__name__)

# Try to import jsonschema
try:
    import jsonschema
    from jsonschema import Draft7Validator, ValidationError as JsonSchemaValidationError
    HAS_JSONSCHEMA = True
except ImportError:
    HAS_JSONSCHEMA = False
    logger.warning("jsonschema not available, using Pydantic only")


class SchemaValidator:
    """Validate data against JSON Schema or Pydantic models."""

    def __init__(
        self,
        schema: Optional[Dict[str, Any]] = None,
        pydantic_model: Optional[Type[BaseModel]] = None,
        coerce_types: bool = True,
        strict: bool = False,
        custom_validators: Optional[Dict[str, Callable]] = None,
    ):
        """Initialize schema validator.

        Args:
            schema: JSON Schema dict
            pydantic_model: Pydantic model class
            coerce_types: Try to coerce types
            strict: Strict validation mode
            custom_validators: Custom validation functions
        """
        self.schema = schema
        self.pydantic_model = pydantic_model
        self.coerce_types = coerce_types
        self.strict = strict
        self.custom_validators = custom_validators or {}

        # Compile JSON Schema validator
        self._json_validator = None
        if schema and HAS_JSONSCHEMA:
            try:
                self._json_validator = Draft7Validator(schema)
            except Exception as e:
                logger.error(f"Invalid JSON Schema: {e}")

    def validate(self, data: Any) -> SchemaValidationResult:
        """Validate data against schema.

        Args:
            data: Data to validate

        Returns:
            SchemaValidationResult
        """
        start_time = time.time()
        errors: List[SchemaValidationError] = []
        warnings: List[SchemaValidationError] = []
        coerced_value = data

        # Parse JSON string if needed
        if isinstance(data, str):
            try:
                data = json.loads(data)
                coerced_value = data
            except json.JSONDecodeError as e:
                validation_time = (time.time() - start_time) * 1000
                return SchemaValidationResult(
                    valid=False,
                    errors=[
                        SchemaValidationError(
                            path="$",
                            message=f"Invalid JSON: {str(e)}",
                            value=data[:100] if len(data) > 100 else data,
                            error_type="json_parse_error",
                        )
                    ],
                    validation_time_ms=validation_time,
                )

        # Validate with JSON Schema
        if self._json_validator:
            json_errors = self._validate_json_schema(data)
            errors.extend(json_errors)

        # Validate with Pydantic model
        if self.pydantic_model:
            pydantic_result = self._validate_pydantic(data)
            errors.extend(pydantic_result["errors"])
            if pydantic_result["coerced"]:
                coerced_value = pydantic_result["coerced"]

        # Run custom validators
        for name, validator in self.custom_validators.items():
            try:
                result = validator(data)
                if isinstance(result, str):
                    # String result = error message
                    errors.append(
                        SchemaValidationError(
                            path="$",
                            message=result,
                            error_type=f"custom_{name}",
                        )
                    )
                elif result is False:
                    errors.append(
                        SchemaValidationError(
                            path="$",
                            message=f"Custom validator '{name}' failed",
                            error_type=f"custom_{name}",
                        )
                    )
            except Exception as e:
                errors.append(
                    SchemaValidationError(
                        path="$",
                        message=f"Custom validator '{name}' error: {str(e)}",
                        error_type=f"custom_{name}_error",
                    )
                )

        validation_time = (time.time() - start_time) * 1000

        return SchemaValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            coerced_value=coerced_value if self.coerce_types else None,
            validation_time_ms=validation_time,
        )

    def _validate_json_schema(self, data: Any) -> List[SchemaValidationError]:
        """Validate against JSON Schema.

        Args:
            data: Data to validate

        Returns:
            List of errors
        """
        errors = []

        if not self._json_validator:
            return errors

        for error in self._json_validator.iter_errors(data):
            path = "$." + ".".join(str(p) for p in error.absolute_path) if error.absolute_path else "$"
            errors.append(
                SchemaValidationError(
                    path=path,
                    message=error.message,
                    value=error.instance,
                    expected=str(error.schema.get("type", "unknown")),
                    error_type="json_schema",
                )
            )

        return errors

    def _validate_pydantic(self, data: Any) -> Dict[str, Any]:
        """Validate against Pydantic model.

        Args:
            data: Data to validate

        Returns:
            Dict with errors and coerced value
        """
        errors = []
        coerced = None

        if not self.pydantic_model:
            return {"errors": errors, "coerced": coerced}

        try:
            if isinstance(data, dict):
                instance = self.pydantic_model(**data)
            else:
                instance = self.pydantic_model.model_validate(data)
            coerced = instance.model_dump()
        except ValidationError as e:
            for err in e.errors():
                path = "$." + ".".join(str(p) for p in err["loc"]) if err["loc"] else "$"
                errors.append(
                    SchemaValidationError(
                        path=path,
                        message=err["msg"],
                        value=err.get("input"),
                        expected=err["type"],
                        error_type="pydantic",
                    )
                )

        return {"errors": errors, "coerced": coerced}

    def is_valid(self, data: Any) -> bool:
        """Quick check if data is valid.

        Args:
            data: Data to validate

        Returns:
            True if valid
        """
        return self.validate(data).valid

    def add_custom_validator(self, name: str, validator: Callable):
        """Add a custom validator.

        Args:
            name: Validator name
            validator: Validator function (return True/False or error string)
        """
        self.custom_validators[name] = validator


class OutputSchemaValidator:
    """Validator for LLM outputs with common patterns."""

    def __init__(self):
        """Initialize output validator."""
        self._validators: Dict[str, SchemaValidator] = {}
        self._register_common_schemas()

    def _register_common_schemas(self):
        """Register common output schemas."""
        # JSON object
        self.register(
            "json_object",
            schema={"type": "object"},
        )

        # JSON array
        self.register(
            "json_array",
            schema={"type": "array"},
        )

        # String response
        self.register(
            "string",
            schema={"type": "string"},
        )

        # Boolean response
        self.register(
            "boolean",
            schema={"type": "boolean"},
        )

        # Number response
        self.register(
            "number",
            schema={"type": "number"},
        )

        # List of strings
        self.register(
            "string_list",
            schema={
                "type": "array",
                "items": {"type": "string"},
            },
        )

        # Key-value pairs
        self.register(
            "key_value",
            schema={
                "type": "object",
                "additionalProperties": {"type": "string"},
            },
        )

        # Classification result
        self.register(
            "classification",
            schema={
                "type": "object",
                "properties": {
                    "label": {"type": "string"},
                    "confidence": {"type": "number", "minimum": 0, "maximum": 1},
                },
                "required": ["label"],
            },
        )

        # Entity extraction result
        self.register(
            "entities",
            schema={
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "text": {"type": "string"},
                        "type": {"type": "string"},
                        "start": {"type": "integer"},
                        "end": {"type": "integer"},
                    },
                    "required": ["text", "type"],
                },
            },
        )

        # Question answering result
        self.register(
            "qa_response",
            schema={
                "type": "object",
                "properties": {
                    "answer": {"type": "string"},
                    "confidence": {"type": "number"},
                    "sources": {"type": "array", "items": {"type": "string"}},
                },
                "required": ["answer"],
            },
        )

        # Structured summary
        self.register(
            "summary",
            schema={
                "type": "object",
                "properties": {
                    "summary": {"type": "string"},
                    "key_points": {"type": "array", "items": {"type": "string"}},
                    "word_count": {"type": "integer"},
                },
                "required": ["summary"],
            },
        )

    def register(
        self,
        name: str,
        schema: Optional[Dict[str, Any]] = None,
        pydantic_model: Optional[Type[BaseModel]] = None,
        **kwargs,
    ):
        """Register a schema validator.

        Args:
            name: Validator name
            schema: JSON Schema
            pydantic_model: Pydantic model
            **kwargs: Additional arguments for SchemaValidator
        """
        self._validators[name] = SchemaValidator(
            schema=schema,
            pydantic_model=pydantic_model,
            **kwargs,
        )

    def validate(
        self,
        data: Any,
        schema_name: Optional[str] = None,
        schema: Optional[Dict[str, Any]] = None,
        pydantic_model: Optional[Type[BaseModel]] = None,
    ) -> SchemaValidationResult:
        """Validate output data.

        Args:
            data: Data to validate
            schema_name: Name of registered schema
            schema: Custom JSON Schema (overrides schema_name)
            pydantic_model: Custom Pydantic model

        Returns:
            SchemaValidationResult
        """
        if schema or pydantic_model:
            # Use custom schema
            validator = SchemaValidator(
                schema=schema,
                pydantic_model=pydantic_model,
            )
            return validator.validate(data)
        elif schema_name:
            if schema_name not in self._validators:
                return SchemaValidationResult(
                    valid=False,
                    errors=[
                        SchemaValidationError(
                            path="$",
                            message=f"Unknown schema: {schema_name}",
                            error_type="unknown_schema",
                        )
                    ],
                )
            return self._validators[schema_name].validate(data)
        else:
            # No schema specified, just check if it's valid JSON
            if isinstance(data, str):
                try:
                    json.loads(data)
                    return SchemaValidationResult(valid=True)
                except json.JSONDecodeError as e:
                    return SchemaValidationResult(
                        valid=False,
                        errors=[
                            SchemaValidationError(
                                path="$",
                                message=f"Invalid JSON: {str(e)}",
                                error_type="json_parse_error",
                            )
                        ],
                    )
            return SchemaValidationResult(valid=True)

    def list_schemas(self) -> List[str]:
        """List registered schema names.

        Returns:
            List of schema names
        """
        return list(self._validators.keys())


class ResponseValidator:
    """Validate LLM responses for common issues."""

    def __init__(
        self,
        min_length: int = 1,
        max_length: Optional[int] = None,
        required_fields: Optional[List[str]] = None,
        forbidden_patterns: Optional[List[str]] = None,
        required_patterns: Optional[List[str]] = None,
    ):
        """Initialize response validator.

        Args:
            min_length: Minimum response length
            max_length: Maximum response length
            required_fields: Required JSON fields
            forbidden_patterns: Patterns that must not appear
            required_patterns: Patterns that must appear
        """
        self.min_length = min_length
        self.max_length = max_length
        self.required_fields = required_fields or []
        self.forbidden_patterns = forbidden_patterns or []
        self.required_patterns = required_patterns or []

        # Compile patterns
        import re
        self._forbidden_compiled = [re.compile(p, re.IGNORECASE) for p in self.forbidden_patterns]
        self._required_compiled = [re.compile(p, re.IGNORECASE) for p in self.required_patterns]

    def validate(self, response: Union[str, Dict[str, Any]]) -> SchemaValidationResult:
        """Validate a response.

        Args:
            response: Response to validate

        Returns:
            SchemaValidationResult
        """
        start_time = time.time()
        errors: List[SchemaValidationError] = []
        warnings: List[SchemaValidationError] = []

        # Convert to string for length/pattern checks
        if isinstance(response, dict):
            text = json.dumps(response)
            data = response
        else:
            text = str(response)
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = None

        # Length checks
        if len(text) < self.min_length:
            errors.append(
                SchemaValidationError(
                    path="$",
                    message=f"Response too short: {len(text)} < {self.min_length}",
                    error_type="min_length",
                )
            )

        if self.max_length and len(text) > self.max_length:
            errors.append(
                SchemaValidationError(
                    path="$",
                    message=f"Response too long: {len(text)} > {self.max_length}",
                    error_type="max_length",
                )
            )

        # Required fields (for JSON responses)
        if data and isinstance(data, dict):
            for field in self.required_fields:
                if field not in data:
                    errors.append(
                        SchemaValidationError(
                            path=f"$.{field}",
                            message=f"Missing required field: {field}",
                            error_type="missing_field",
                        )
                    )

        # Forbidden patterns
        for i, pattern in enumerate(self._forbidden_compiled):
            if pattern.search(text):
                errors.append(
                    SchemaValidationError(
                        path="$",
                        message=f"Contains forbidden pattern: {self.forbidden_patterns[i]}",
                        error_type="forbidden_pattern",
                    )
                )

        # Required patterns
        for i, pattern in enumerate(self._required_compiled):
            if not pattern.search(text):
                errors.append(
                    SchemaValidationError(
                        path="$",
                        message=f"Missing required pattern: {self.required_patterns[i]}",
                        error_type="missing_pattern",
                    )
                )

        # Check for common LLM issues
        llm_issues = self._check_llm_issues(text)
        warnings.extend(llm_issues)

        validation_time = (time.time() - start_time) * 1000

        return SchemaValidationResult(
            valid=len(errors) == 0,
            errors=errors,
            warnings=warnings,
            validation_time_ms=validation_time,
        )

    def _check_llm_issues(self, text: str) -> List[SchemaValidationError]:
        """Check for common LLM response issues.

        Args:
            text: Response text

        Returns:
            List of warnings
        """
        warnings = []

        # Check for refusal patterns
        refusal_patterns = [
            r"I (?:cannot|can't|am unable to|won't)",
            r"I apologize,? but",
            r"As an AI,? I",
            r"I'm sorry,? (?:but )?I (?:cannot|can't)",
        ]
        import re
        for pattern in refusal_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                warnings.append(
                    SchemaValidationError(
                        path="$",
                        message="Response may contain a refusal",
                        error_type="possible_refusal",
                    )
                )
                break

        # Check for hallucination indicators
        hallucination_patterns = [
            r"(?:I think|I believe|I assume|probably|likely|might be)",
            r"(?:As of my|my knowledge|my training)",
        ]
        for pattern in hallucination_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                warnings.append(
                    SchemaValidationError(
                        path="$",
                        message="Response may contain uncertainty/hallucination indicators",
                        error_type="possible_hallucination",
                    )
                )
                break

        # Check for incomplete response
        if text.rstrip().endswith(("...", "…", ",", "and", "or", "but")):
            warnings.append(
                SchemaValidationError(
                    path="$",
                    message="Response may be truncated or incomplete",
                    error_type="possible_truncation",
                )
            )

        return warnings


# Global validator
_default_output_validator: Optional[OutputSchemaValidator] = None


def get_output_validator() -> OutputSchemaValidator:
    """Get the default output schema validator.

    Returns:
        OutputSchemaValidator instance
    """
    global _default_output_validator
    if _default_output_validator is None:
        _default_output_validator = OutputSchemaValidator()
    return _default_output_validator


def validate_output(
    data: Any,
    schema_name: Optional[str] = None,
    schema: Optional[Dict[str, Any]] = None,
    pydantic_model: Optional[Type[BaseModel]] = None,
) -> SchemaValidationResult:
    """Convenience function to validate output.

    Args:
        data: Data to validate
        schema_name: Name of registered schema
        schema: Custom JSON Schema
        pydantic_model: Custom Pydantic model

    Returns:
        SchemaValidationResult
    """
    validator = get_output_validator()
    return validator.validate(
        data,
        schema_name=schema_name,
        schema=schema,
        pydantic_model=pydantic_model,
    )


def reset_output_validator() -> None:
    """Reset the global output validator for test isolation."""
    global _default_output_validator
    _default_output_validator = None
