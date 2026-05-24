def test_import_package():
    import nvgf

    assert nvgf is not None


def test_qutip_available():
    import qutip

    assert isinstance(qutip.__version__, str)
    assert qutip.__version__ != ""


def test_qutip_linalg_sane():
    import qutip

    sx = qutip.sigmax()
    assert sx.shape == (2, 2)
    assert (sx.dag() - sx).norm() < 1e-12


def test_style_module_imports():
    from nvgf.style import PALETTE, apply_style, save_figure  # noqa: F401

    apply_style()
    assert isinstance(PALETTE, dict)
    for key in ("markovian", "non_markovian", "accent", "baseline"):
        assert key in PALETTE
