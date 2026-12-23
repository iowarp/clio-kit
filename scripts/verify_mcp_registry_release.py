"""Verify and inspect MCP Registry server versions against local manifests."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Callable, Literal, Sequence


DEFAULT_REGISTRY_BASE_URL = "https://registry.modelcontextprotocol.io"
MAX_DOCUMENT_BYTES = 2 * 1024 * 1024
SHARED_LAUNCHER_REGISTRY_TYPE = "pypi"
SHARED_LAUNCHER_IDENTIFIER = "clio-kit"
STABLE_RELEASE_VERSION_PATTERN = re.compile(
    r"^(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)\.(0|[1-9][0-9]*)$"
)
SERVER_FIELDS = frozenset(
    {
        "$schema",
        "name",
        "description",
        "title",
        "repository",
        "version",
        "websiteUrl",
        "icons",
        "packages",
        "remotes",
        "_meta",
    }
)
PACKAGE_FIELDS = frozenset(
    {
        "registryType",
        "registryBaseUrl",
        "identifier",
        "version",
        "fileSha256",
        "runtimeHint",
        "transport",
        "runtimeArguments",
        "packageArguments",
        "environmentVariables",
    }
)
LOCAL_DISCOVERY_EXTENSION_FIELDS = frozenset(
    {"tools", "resources", "resource_templates", "prompts", "tags", "scope"}
)


class RegistryVerificationError(RuntimeError):
    """Raised when an existing registry version differs from the release input."""


class RegistryNotFoundError(RegistryVerificationError):
    """Raised when the requested server version is not registered (HTTP 404)."""


class RegistryTransportError(RegistryVerificationError):
    """Raised on non-404 HTTP, network, or malformed registry response errors."""


class RegistryMismatchError(RegistryVerificationError):
    """Raised when an existing registry entry does not match the local manifest."""


class RegistryInactiveError(RegistryMismatchError):
    """Raised when a matching registry version is present but not yet active."""


@dataclass(frozen=True)
class RegistryInspectionResult:
    """Classification of one local server manifest against the live registry."""

    status: Literal["exact", "already_published", "missing"]
    server_name: str
    version: str
    registered_launcher_version: str | None = None
    expected_launcher_version: str | None = None


def _load_json_object(path: Path) -> dict[str, Any]:
    """Load one bounded UTF-8 JSON object from disk."""
    payload = path.read_bytes()
    if len(payload) > MAX_DOCUMENT_BYTES:
        raise RegistryVerificationError(f"manifest is too large: {path}")
    try:
        document = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RegistryVerificationError(f"invalid manifest JSON: {path}") from exc
    if not isinstance(document, dict):
        raise RegistryVerificationError("manifest must be a JSON object")
    return document


def _registry_manifest_projection(manifest: dict[str, Any]) -> dict[str, Any]:
    """Project local extensions onto the official registry ServerDetail model."""
    unknown_server_fields = sorted(
        set(manifest) - SERVER_FIELDS - LOCAL_DISCOVERY_EXTENSION_FIELDS
    )
    if unknown_server_fields:
        raise RegistryVerificationError(
            f"manifest contains unknown unregistered fields: {unknown_server_fields!r}"
        )
    projected = {key: manifest[key] for key in SERVER_FIELDS if key in manifest}
    packages = manifest.get("packages")
    if not isinstance(packages, list) or not packages:
        raise RegistryVerificationError("manifest must contain at least one package")
    projected_packages: list[dict[str, Any]] = []
    for index, package in enumerate(packages):
        if not isinstance(package, dict):
            raise RegistryVerificationError(f"packages[{index}] must be an object")
        unknown = sorted(set(package) - PACKAGE_FIELDS)
        if unknown:
            raise RegistryVerificationError(
                f"packages[{index}] contains unregistered fields: {unknown!r}"
            )
        projected_packages.append(
            {key: package[key] for key in PACKAGE_FIELDS if key in package}
        )
    projected["packages"] = projected_packages
    for key in ("name", "version", "description"):
        if not isinstance(projected.get(key), str) or not projected[key]:
            raise RegistryVerificationError(
                f"manifest {key} must be a non-empty string"
            )
    return projected


def _package_coordinates(manifest: dict[str, Any]) -> list[tuple[str, str, str, str]]:
    """Return ordered immutable package coordinates from a registry manifest."""
    packages = manifest.get("packages")
    if not isinstance(packages, list) or not packages:
        raise RegistryVerificationError("registered manifest has no packages")
    coordinates: list[tuple[str, str, str, str]] = []
    for index, package in enumerate(packages):
        if not isinstance(package, dict):
            raise RegistryVerificationError(
                f"registered packages[{index}] must be an object"
            )
        registry_type = package.get("registryType")
        registry_base_url = package.get("registryBaseUrl", "")
        identifier = package.get("identifier")
        version = package.get("version")
        if (
            not isinstance(registry_type, str)
            or not registry_type
            or not isinstance(registry_base_url, str)
            or not isinstance(identifier, str)
            or not identifier
            or not isinstance(version, str)
            or not version
        ):
            raise RegistryVerificationError(
                f"packages[{index}] has an incomplete immutable coordinate"
            )
        coordinates.append((registry_type, registry_base_url, identifier, version))
    if len(coordinates) != len(set(coordinates)):
        raise RegistryVerificationError(
            "manifest contains duplicate package coordinates"
        )
    return coordinates


def _fetch_registry_document(url: str, timeout: float) -> dict[str, Any]:
    """Fetch one bounded registry response over HTTPS."""
    request = urllib.request.Request(
        url,
        headers={
            "Accept": "application/json",
            "User-Agent": "clio-kit-release-verifier/1",
        },
    )
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            content_length = response.headers.get("Content-Length")
            if content_length is not None:
                try:
                    declared_size = int(content_length)
                except ValueError as exc:
                    raise RegistryTransportError(
                        "registry returned an invalid Content-Length"
                    ) from exc
                if declared_size > MAX_DOCUMENT_BYTES:
                    raise RegistryTransportError("registry response is too large")
            payload = response.read(MAX_DOCUMENT_BYTES + 1)
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            raise RegistryNotFoundError(f"registry version not found: {exc}") from exc
        raise RegistryTransportError(f"could not read registry version: {exc}") from exc
    except (OSError, urllib.error.URLError) as exc:
        raise RegistryTransportError(f"could not read registry version: {exc}") from exc
    if len(payload) > MAX_DOCUMENT_BYTES:
        raise RegistryTransportError("registry response is too large")
    try:
        document = json.loads(payload.decode("utf-8", errors="strict"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise RegistryTransportError("registry returned invalid JSON") from exc
    if not isinstance(document, dict):
        raise RegistryTransportError("registry response must be a JSON object")
    return document


def _parse_stable_release_version(value: Any) -> tuple[int, int, int] | None:
    """Parse a strict stable X.Y.Z release version, returning None otherwise."""
    if not isinstance(value, str):
        return None
    match = STABLE_RELEASE_VERSION_PATTERN.fullmatch(value)
    if match is None:
        return None
    return (int(match.group(1)), int(match.group(2)), int(match.group(3)))


def _prior_launcher_version_pair(
    expected: dict[str, Any],
    registered: dict[str, Any],
) -> tuple[str, str] | None:
    """Return (registered, expected) launcher versions if ONLY the shared wheel advanced.

    When clio-kit cuts a new wheel release without bumping an unchanged server's
    contract version, local server.json advances the shared `clio-kit` PyPI
    package version while the immutable registry entry retains the earlier
    stable `clio-kit` release that published that server version. Any other
    field change, non-clio-kit package version change, or newer/non-stable
    registered version is a true mismatch and returns None.
    """
    if set(expected) != set(registered):
        return None
    for key in expected:
        if key != "packages" and expected[key] != registered[key]:
            return None

    expected_packages = expected.get("packages")
    registered_packages = registered.get("packages")
    if (
        not isinstance(expected_packages, list)
        or not isinstance(registered_packages, list)
        or len(expected_packages) != len(registered_packages)
    ):
        return None

    found_pair: tuple[str, str] | None = None
    for exp_pkg, reg_pkg in zip(expected_packages, registered_packages):
        if not isinstance(exp_pkg, dict) or not isinstance(reg_pkg, dict):
            return None
        if exp_pkg == reg_pkg:
            continue
        if set(exp_pkg) != set(reg_pkg):
            return None
        if (
            exp_pkg.get("registryType") != SHARED_LAUNCHER_REGISTRY_TYPE
            or reg_pkg.get("registryType") != SHARED_LAUNCHER_REGISTRY_TYPE
            or exp_pkg.get("identifier") != SHARED_LAUNCHER_IDENTIFIER
            or reg_pkg.get("identifier") != SHARED_LAUNCHER_IDENTIFIER
            or exp_pkg.get("registryBaseUrl", "") != ""
            or reg_pkg.get("registryBaseUrl", "") != ""
        ):
            return None
        for key in exp_pkg:
            if key != "version" and exp_pkg[key] != reg_pkg[key]:
                return None
        reg_version = reg_pkg.get("version")
        exp_version = exp_pkg.get("version")
        parsed_reg = _parse_stable_release_version(reg_version)
        parsed_exp = _parse_stable_release_version(exp_version)
        if parsed_reg is None or parsed_exp is None or not (parsed_reg < parsed_exp):
            return None
        pair = (str(reg_version), str(exp_version))
        if found_pair is not None and found_pair != pair:
            return None
        found_pair = pair
    return found_pair


def _launcher_version_from_manifest(manifest: dict[str, Any]) -> str | None:
    """Return the shared clio-kit PyPI package version when present."""
    packages = manifest.get("packages")
    if not isinstance(packages, list):
        return None
    for package in packages:
        if (
            isinstance(package, dict)
            and package.get("registryType") == SHARED_LAUNCHER_REGISTRY_TYPE
            and package.get("identifier") == SHARED_LAUNCHER_IDENTIFIER
            and package.get("registryBaseUrl", "") == ""
            and isinstance(package.get("version"), str)
        ):
            return package["version"]
    return None


def _without_package_versions(manifest: dict[str, Any]) -> dict[str, Any]:
    """Copy manifest without package version fields to isolate non-coordinate drift."""
    masked = dict(manifest)
    packages = manifest.get("packages")
    if isinstance(packages, list):
        masked_packages: list[Any] = []
        for package in packages:
            if isinstance(package, dict):
                pkg_copy = dict(package)
                pkg_copy.pop("version", None)
                masked_packages.append(pkg_copy)
            else:
                masked_packages.append(package)
        masked["packages"] = masked_packages
    return masked


def _first_difference(expected: Any, actual: Any, path: str = "server") -> str:
    """Return a bounded description of the first structural difference."""
    if type(expected) is not type(actual):
        return (
            f"{path}: expected {type(expected).__name__}, got {type(actual).__name__}"
        )
    if isinstance(expected, dict):
        expected_keys = set(expected)
        actual_keys = set(actual)
        if expected_keys != actual_keys:
            missing = sorted(expected_keys - actual_keys)
            unexpected = sorted(actual_keys - expected_keys)
            return f"{path}: missing={missing!r}, unexpected={unexpected!r}"
        for key in sorted(expected):
            if expected[key] != actual[key]:
                return _first_difference(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        if len(expected) != len(actual):
            return f"{path}: expected {len(expected)} items, got {len(actual)}"
        for index, value in enumerate(expected):
            if value != actual[index]:
                return _first_difference(value, actual[index], f"{path}[{index}]")
    return f"{path}: values differ"


def inspect_registry_version(
    manifest_path: Path,
    *,
    registry_base_url: str = DEFAULT_REGISTRY_BASE_URL,
    timeout: float = 20.0,
    allow_prior_launcher_version: bool = False,
) -> RegistryInspectionResult:
    """Classify one manifest against the live MCP Registry.

    Returns:
      - status="missing" when the registry responds with HTTP 404.
      - status="exact" when the active registered entry matches server.json exactly.
      - status="already_published" (only when allow_prior_launcher_version=True)
        when the active registered entry matches every field except an earlier
        stable `clio-kit` PyPI launcher version.

    Raises:
      - RegistryMismatchError / RegistryInactiveError for true mismatches.
      - RegistryTransportError for non-404 HTTP, network, or malformed responses.
    """
    local_manifest = _load_json_object(manifest_path)
    expected = _registry_manifest_projection(local_manifest)
    server_name = expected["name"]
    version = expected["version"]
    expected_launcher = _launcher_version_from_manifest(expected)
    encoded_name = urllib.parse.quote(server_name, safe="")
    encoded_version = urllib.parse.quote(version, safe="")
    url = (
        f"{registry_base_url.rstrip('/')}/v0.1/servers/"
        f"{encoded_name}/versions/{encoded_version}"
    )
    try:
        response = _fetch_registry_document(url, timeout)
    except RegistryNotFoundError:
        return RegistryInspectionResult(
            status="missing",
            server_name=server_name,
            version=version,
            expected_launcher_version=expected_launcher,
        )

    registered = response.get("server")
    if not isinstance(registered, dict):
        raise RegistryTransportError("registry response omitted server manifest")

    expected_coordinates = _package_coordinates(expected)
    actual_coordinates = _package_coordinates(registered)

    status: Literal["exact", "already_published"]
    registered_launcher = _launcher_version_from_manifest(registered)

    if actual_coordinates == expected_coordinates and registered == expected:
        status = "exact"
    elif allow_prior_launcher_version:
        pair = _prior_launcher_version_pair(expected, registered)
        if pair is None:
            masked_expected = _without_package_versions(expected)
            masked_registered = _without_package_versions(registered)
            if masked_expected != masked_registered:
                raise RegistryMismatchError(
                    "registered manifest differs from server.json: "
                    + _first_difference(masked_expected, masked_registered)
                )
            if actual_coordinates != expected_coordinates:
                raise RegistryMismatchError(
                    "registered package coordinates differ from server.json: "
                    f"expected {expected_coordinates!r}, got {actual_coordinates!r}"
                )
            raise RegistryMismatchError(
                "registered manifest differs from server.json: "
                + _first_difference(expected, registered)
            )
        registered_launcher, expected_launcher = pair
        status = "already_published"
    else:
        if actual_coordinates != expected_coordinates:
            raise RegistryMismatchError(
                "registered package coordinates differ from server.json: "
                f"expected {expected_coordinates!r}, got {actual_coordinates!r}"
            )
        raise RegistryMismatchError(
            "registered manifest differs from server.json: "
            + _first_difference(expected, registered)
        )

    metadata = response.get("_meta")
    if not isinstance(metadata, dict):
        raise RegistryTransportError("registry response omitted official metadata")
    official = metadata.get("io.modelcontextprotocol.registry/official")
    if not isinstance(official, dict) or official.get("status") != "active":
        raise RegistryInactiveError("registered server version is not active")

    return RegistryInspectionResult(
        status=status,
        server_name=server_name,
        version=version,
        registered_launcher_version=registered_launcher,
        expected_launcher_version=expected_launcher,
    )


def verify_registry_version(
    manifest_path: Path,
    *,
    registry_base_url: str = DEFAULT_REGISTRY_BASE_URL,
    timeout: float = 20.0,
    allow_prior_launcher_version: bool = False,
) -> RegistryInspectionResult:
    """Require an active registered version matching the local manifest."""
    result = inspect_registry_version(
        manifest_path,
        registry_base_url=registry_base_url,
        timeout=timeout,
        allow_prior_launcher_version=allow_prior_launcher_version,
    )
    if result.status == "missing":
        raise RegistryNotFoundError(
            f"registry version not found: {result.server_name}@{result.version}"
        )
    return result


def verify_registry_version_with_retries(
    manifest_path: Path,
    *,
    registry_base_url: str = DEFAULT_REGISTRY_BASE_URL,
    timeout: float = 20.0,
    attempts: int = 1,
    retry_delay: float = 0.0,
    allow_prior_launcher_version: bool = False,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> RegistryInspectionResult:
    """Verify a registered version, retrying only transient/propagation states.

    Immutable content or package-coordinate mismatches fail immediately instead
    of sleeping through repeated polls.
    """
    if attempts < 1 or retry_delay < 0 or timeout <= 0:
        raise ValueError(
            "attempts and timeout must be positive; retry-delay cannot be negative"
        )
    last_error: RegistryVerificationError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return verify_registry_version(
                manifest_path,
                registry_base_url=registry_base_url,
                timeout=timeout,
                allow_prior_launcher_version=allow_prior_launcher_version,
            )
        except (
            RegistryNotFoundError,
            RegistryTransportError,
            RegistryInactiveError,
        ) as exc:
            last_error = exc
            if attempt < attempts:
                sleep_fn(retry_delay)
    assert last_error is not None
    raise last_error


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--registry-base-url",
        default=DEFAULT_REGISTRY_BASE_URL,
    )
    parser.add_argument("--timeout", type=float, default=20.0)
    parser.add_argument("--attempts", type=int, default=1)
    parser.add_argument("--retry-delay", type=float, default=0.0)
    parser.add_argument(
        "--allow-prior-launcher-version",
        action="store_true",
        help=(
            "Accept an active already-published version whose only difference "
            "is an earlier stable clio-kit PyPI package version."
        ),
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the registry verification CLI."""
    args = _parser().parse_args(argv)
    if args.attempts < 1 or args.retry_delay < 0 or args.timeout <= 0:
        raise SystemExit(
            "attempts and timeout must be positive; retry-delay cannot be negative"
        )
    try:
        result = verify_registry_version_with_retries(
            args.manifest,
            registry_base_url=args.registry_base_url,
            timeout=args.timeout,
            attempts=args.attempts,
            retry_delay=args.retry_delay,
            allow_prior_launcher_version=args.allow_prior_launcher_version,
        )
    except RegistryVerificationError as exc:
        raise SystemExit(str(exc)) from exc
    if result.status == "already_published":
        print(
            f"Verified existing MCP Registry version ({result.server_name}@"
            f"{result.version}, clio-kit {result.registered_launcher_version} -> "
            f"{result.expected_launcher_version}): {args.manifest}"
        )
    else:
        print(f"Verified exact MCP Registry version: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
