import tarfile
import tomllib
import zipfile

import pytest

import silver_build_backend
import silverlang.__main__


def test_pyproject_declares_open_source_language_module():
    pyproject = tomllib.loads(open("pyproject.toml", encoding="utf-8").read())
    project = pyproject["project"]

    assert project["name"] == "silver-lang"
    assert project["license"] == "Apache-2.0"
    assert project["scripts"]["silver"] == "silverlang.tools.cli:main"
    assert project["urls"]["Repository"].endswith("silver.sv")
    assert "Typing :: Typed" in project["classifiers"]


def test_module_runner_exposes_cli_main():
    with pytest.raises(SystemExit) as raised:
        silverlang.__main__.main(["--help"])

    assert raised.value.code == 0


def test_dependency_free_wheel_contains_public_package_surface(tmp_path):
    wheel_name = silver_build_backend.build_wheel(tmp_path)
    wheel_path = tmp_path / wheel_name

    with zipfile.ZipFile(wheel_path) as archive:
        names = set(archive.namelist())
        metadata = archive.read("silver_lang-0.1.0.dist-info/METADATA").decode("utf-8")
        entry_points = archive.read(
            "silver_lang-0.1.0.dist-info/entry_points.txt"
        ).decode("utf-8")

    assert "silverlang/__init__.py" in names
    assert "silverlang/__main__.py" in names
    assert "silverlang/py.typed" in names
    assert "silver_lang-0.1.0.dist-info/licenses/LICENSE" in names
    assert "Name: silver-lang" in metadata
    assert "License-File: LICENSE" in metadata
    assert (
        "Project-URL: Repository, https://github.com/adfgdartec/silver.sv" in metadata
    )
    assert "silver=silverlang.tools.cli:main" in entry_points


def test_source_distribution_is_source_only_and_documented(tmp_path):
    sdist_name = silver_build_backend.build_sdist(tmp_path)
    sdist_path = tmp_path / sdist_name

    with tarfile.open(sdist_path, "r:gz") as archive:
        names = set(archive.getnames())

    root = "silver-lang-0.1.0"
    assert f"{root}/README.md" in names
    assert f"{root}/LICENSE" in names
    assert f"{root}/CONTRIBUTING.md" in names
    assert f"{root}/SECURITY.md" in names
    assert f"{root}/docs/index.md" in names
    assert f"{root}/docs/voice.md" in names
    assert f"{root}/silverlang/__init__.py" in names
    assert f"{root}/tests/test_open_source_package.py" in names
    assert not any("__pycache__" in name for name in names)
    assert not any(name.startswith(f"{root}/artifacts/") for name in names)
