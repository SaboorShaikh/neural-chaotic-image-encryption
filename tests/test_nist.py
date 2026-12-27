"""Every test of evaluation/nist.py must reproduce Appendix B of NIST SP 800-22 Rev. 1a."""
import pytest
from evaluation import nist
from tests.nist_reference import APPENDIX_B, MEMBER, constants

SEQ = constants()


@pytest.mark.parametrize("name", list(APPENDIX_B))
def test_appendix_b(name):
    for b, want in zip(SEQ, APPENDIX_B[name]):
        got = nist.TESTS[name](b)
        if name in MEMBER:
            got = [got[MEMBER[name]]]
        want = want if isinstance(want, tuple) else (want,)
        assert [round(g, 6) for g in got[:len(want)]] == pytest.approx(want, abs=1.5e-6), name
