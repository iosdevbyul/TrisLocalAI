import plistlib
from pathlib import Path

from tris_local_ai.service import LABEL, launch_agent


def test_launch_agent_preserves_paths_and_no_restart(tmp_path: Path) -> None:
    python = tmp_path / "path with spaces" / "python"
    state = tmp_path / "state"
    logs = state / "logs"
    agent = plistlib.loads(plistlib.dumps(launch_agent(python, state, logs)))
    assert agent["Label"] == LABEL
    assert agent["ProgramArguments"] == [
        str(python), "-m", "tris_local_ai.coordinator", "serve"
    ]
    assert agent["EnvironmentVariables"]["TRIS_LOCAL_AI_STATE_DIR"] == str(state)
    assert agent["KeepAlive"] is False
    assert agent["RunAtLoad"] is True
