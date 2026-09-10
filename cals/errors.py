class CalsError(RuntimeError):
    """Base exception for CALS failures."""


class CalsConfigError(CalsError):
    """Raised when cals.yaml is missing or invalid."""


class CalsDependencyError(CalsError):
    """Raised when llama-cpp-python cannot satisfy the configured runtime."""


class CalsRuntimeError(CalsError):
    """Raised when a configured llama.cpp runtime cannot be created."""


class CalsUnavailableError(CalsError):
    """Raised when startup validation left the service unhealthy."""
