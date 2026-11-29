import subprocess
import sys


def test_installed_package_imports_without_loading_torch():
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            """
import sys
from importlib.metadata import version

import biprism

assert version(biprism.__name__)
assert "torch" not in sys.modules
""",
        ],
        check=True,
    )
