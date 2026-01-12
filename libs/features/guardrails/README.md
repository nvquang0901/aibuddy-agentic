# Guardrails Package

Shared guardrails and policy enforcement for AI Buddy agents.

## Features

- Hint policy enforcement
- KB search limits
- Sensitivity checks
- Intent validation
- Tool whitelist enforcement

## Usage

```python
from guardrails import HintPolicyGuardrail, KBSearchGuardrail

# Use guardrails in agent pipeline
guardrail = HintPolicyGuardrail(max_hints=3)
```

## Installation

```bash
pip install -e .
```
