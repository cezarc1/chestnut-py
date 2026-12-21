"""What the benchmarks share for the JSON records they write. Loaded by path, like the others."""


def without_serials(value: object) -> object:
    """Return a copy of a telemetry dictionary with every serial number replaced."""
    if isinstance(value, dict):
        return {
            key: "<dock-serial>" if "serial" in str(key) else without_serials(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [without_serials(item) for item in value]
    return value
