"""layup.utilities.debiasing must not import healpy at module level (#607).

healpy is needed only for --debias. Its package import also loads matplotlib
and astropy.coordinates, about 0.5 s in every orbitfit process and worker.
The check runs in a fresh interpreter with healpy blocked, so it does not
depend on what other tests, or sorcha, have already imported.
"""

import subprocess
import sys
import textwrap


def test_debiasing_module_imports_without_healpy():
    code = textwrap.dedent(
        """
        import sys
        sys.modules["healpy"] = None  # any "import healpy" now raises ImportError
        import layup.utilities.debiasing
        """
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert result.returncode == 0, f"debiasing imports healpy at module level:\n{result.stderr}"
