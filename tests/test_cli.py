from pathlib import Path

import pytest

from rvcstudio.cli import main
from rvcstudio.media import validate_url
from rvcstudio.project import Project


def test_cli_init_and_status(tmp_path, capsys):
    project = str(tmp_path / "音声 Project")
    assert main(["init", project]) == 0
    assert "project" in capsys.readouterr().out
    assert main(["status", project]) == 0
    assert "sources" in capsys.readouterr().out


@pytest.mark.parametrize("url", ["file:///tmp/recording.wav", "http://x:pass@host/audio", "https://"])
def test_url_validation(url):
    with pytest.raises(ValueError):
        validate_url(url)


def test_project_rejects_paths_outside_workspace(tmp_path):
    project = Project(tmp_path / "studio", create=True)
    with pytest.raises(ValueError):
        project.path(str(Path("../outside.wav")))
