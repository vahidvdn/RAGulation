from typer.testing import CliRunner

from ragulation import __version__
from ragulation.cli import app

runner = CliRunner()


def test_version() -> None:
    result = runner.invoke(app, ["version"])
    assert result.exit_code == 0
    assert __version__ in result.stdout


def test_config_masks_secrets() -> None:
    result = runner.invoke(app, ["config"])
    assert result.exit_code == 0
    assert "neo4j_password = **********" in result.stdout
