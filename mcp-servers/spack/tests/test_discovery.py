"""Recipe discovery over real repository trees and real ``spack info`` output.

Discovery walks each registered repo's recipe directory instead of shelling
out to ``spack list``, so these tests build real repo trees under ``tmp_path``.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from spack_mcp import backend, discovery


def _write_package_py(repo_root: Path, name: str) -> Path:
    package_dir = repo_root / "packages" / name
    package_dir.mkdir(parents=True)
    package_py = package_dir / "package.py"
    package_py.write_text('"""A demo package."""\n\nclass Demo:\n    pass\n', encoding="utf-8")
    return package_py


@pytest.mark.parametrize(
    ("spec", "expected"),
    [
        ("hdf5", "hdf5"),
        ("hdf5@1.14.3", "hdf5"),
        ("py-numpy@1.2 +mpi", "py-numpy"),
        ("gcc-runtime%gcc@13", "gcc-runtime"),
        ("hdf5^mpich", "hdf5"),
        ("hdf5/abc123", "hdf5"),
    ],
)
def test_base_package_name_extracts_leading_token(spec: str, expected: str) -> None:
    assert discovery.base_package_name(spec) == expected


def test_parse_repo_list_takes_the_last_column_as_the_path(tmp_path: Path) -> None:
    _write_package_py(tmp_path, "zlib")

    repos = discovery._parse_repo_list(f"builtin    v2.0    {tmp_path}\n")

    assert repos == [discovery.SpackRepoRef(name="builtin", path=tmp_path)]
    scan = discovery._scan_repo(repos[0])
    assert scan.readable is True
    assert set(scan.packages) == {"zlib"}


def test_repo_packages_requires_package_py(tmp_path: Path) -> None:
    repo = discovery.SpackRepoRef(name="builtin", path=tmp_path)
    _write_package_py(tmp_path, "zlib")
    (tmp_path / "packages" / "not-a-recipe").mkdir(parents=True)
    (tmp_path / "packages" / "README.md").write_text("not a recipe dir", encoding="utf-8")

    assert set(discovery._repo_packages(repo)) == {"zlib"}


def test_repo_packages_enforces_entry_cap(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(discovery, "_MAX_PACKAGE_ENTRIES_PER_REPO", 1)
    repo = discovery.SpackRepoRef(name="huge", path=tmp_path)
    _write_package_py(tmp_path, "one")
    _write_package_py(tmp_path, "two")

    with pytest.raises(backend.SpackBackendError) as error:
        discovery._repo_packages(repo)

    assert error.value.code == "response_too_large"


def test_scan_repo_honors_repo_yaml_subdirectory(tmp_path: Path) -> None:
    repo_root = tmp_path / "custom"
    (repo_root / "recipes" / "lammps").mkdir(parents=True)
    (repo_root / "recipes" / "lammps" / "package.py").write_text(
        '"""Demo lammps."""\n\nclass Demo:\n    pass\n', encoding="utf-8"
    )
    (repo_root / "repo.yaml").write_text("subdirectory: recipes\n", encoding="utf-8")

    scan = discovery._scan_repo(discovery.SpackRepoRef(name="custom", path=repo_root))

    assert scan.readable is True
    assert set(scan.packages) == {"lammps"}


def test_search_rejects_empty_query() -> None:
    with pytest.raises(backend.SpackBackendError) as error:
        discovery.search_packages("   ")

    assert error.value.code == "invalid_query"


def test_fuzzy_match_ranks_exact_prefix_substring_then_typo_distance() -> None:
    ranked = discovery._fuzzy_match("numpy", ["py-numpy", "numpy-utils", "scipy", "numpy"]).names

    assert ranked[:3] == ["numpy", "numpy-utils", "py-numpy"]
    assert "scipy" not in ranked
    assert "lammps" in discovery._fuzzy_match("lamps", ["lammps", "gromacs"]).names
    assert discovery._fuzzy_match("py-numpy", ["py_numpy", "numpy"]).names[0] == "py_numpy"


_SPACK_INFO_OUTPUT = """\
AutotoolsPackage:   zlib

Description:
    A free, general-purpose, legally unencumbered lossless
    data-compression library.

Homepage: https://zlib.net

Preferred version:
    1.3.1    https://zlib.net/fossils/zlib-1.3.1.tar.gz

Safe versions:
    1.3.1    https://zlib.net/fossils/zlib-1.3.1.tar.gz
    1.3      https://zlib.net/fossils/zlib-1.3.tar.gz

Deprecated versions:
    None

Variants:
    Name [Default]                 When    Allowed values    Description
    ===========================    ====    ===============   ==============================
    optimize [on]                  --      on, off            Enable -O2/-O3
    pic [on]                       --      on, off             Position-independent code
"""


def test_parse_spack_info_output_extracts_description_versions_variants() -> None:
    parsed = discovery._parse_spack_info_output(_SPACK_INFO_OUTPUT)

    assert parsed is not None
    assert parsed.description == (
        "A free, general-purpose, legally unencumbered lossless data-compression library."
    )
    assert parsed.versions == ["1.3.1", "1.3"]
    assert parsed.variants == ["optimize", "pic"]
    assert parsed.complete is True


def test_parse_package_py_reads_recipes_without_executing_them(tmp_path: Path) -> None:
    package_py = tmp_path / "package.py"
    marker = tmp_path / "executed"
    package_py.write_text(
        '"""Demo."""\n'
        f"open({str(marker)!r}, 'w').close()\n"
        "class Demo:\n"
        "    version(1)\n"
        "    version('1.0')\n"
        "    self.version('1.1')\n"
        "    self.variant('shared', default=True)\n",
        encoding="utf-8",
    )

    description, versions, variants = discovery._parse_package_py(package_py)

    assert description == "Demo."
    assert versions == ["1.0", "1.1"]
    assert variants == ["shared"]
    assert not marker.exists()

    broken = tmp_path / "broken.py"
    broken.write_text("def broken(:\n", encoding="utf-8")
    with pytest.raises(backend.SpackBackendError) as error:
        discovery._parse_package_py(broken)
    assert error.value.code == "package_py_unreadable"
