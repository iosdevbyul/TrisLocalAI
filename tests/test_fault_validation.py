from tris_local_ai.fault_validation import validate_fault


def test_isolated_active_crash() -> None:
    checks = validate_fault()
    assert len(checks) == 9
    assert all(checks.values())
