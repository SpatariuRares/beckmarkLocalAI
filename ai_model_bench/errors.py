"""Domain exceptions used by the benchmark runner."""


class BenchmarkError(Exception):
    """Base class for benchmark errors."""


class ConfigError(BenchmarkError):
    """Raised when a configuration file is invalid."""


class ProviderError(BenchmarkError):
    """Raised when a provider cannot complete a request."""


class ProviderTimeout(ProviderError):
    """Raised when a provider request times out."""
