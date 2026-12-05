def test_package_and_oel_import():
    import open_energy_lab
    import fcr_community  # noqa: F401
    assert open_energy_lab.__name__ == "open_energy_lab"
