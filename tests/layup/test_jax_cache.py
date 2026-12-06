"""layup turns on jax's persistent compilation cache by default (#607).

Each case runs in a fresh interpreter, because the setting is made at import
and jax's config is global to the process.
"""

import os
import subprocess
import sys

_PROBE = (
    "import layup.utilities.orbit_conversion; from jax import config; print(config.jax_compilation_cache_dir)"
)


def _cache_dir_seen(tmp_path, **env):
    full_env = {
        k: v for k, v in os.environ.items() if k not in ("JAX_COMPILATION_CACHE_DIR", "LAYUP_JAX_CACHE")
    }
    full_env["LAYUP_CACHE_DIR"] = str(tmp_path / "layup_cache")
    full_env.update(env)
    out = subprocess.run(
        [sys.executable, "-c", _PROBE], env=full_env, capture_output=True, text=True, check=True
    )
    return out.stdout.strip().splitlines()[-1]


def test_default_cache_is_under_the_layup_cache_dir(tmp_path):
    expected = tmp_path / "layup_cache" / "jax_compilation_cache"
    assert _cache_dir_seen(tmp_path) == str(expected)
    assert expected.is_dir()


def test_user_jax_cache_dir_is_kept(tmp_path):
    mine = str(tmp_path / "mine")
    assert _cache_dir_seen(tmp_path, JAX_COMPILATION_CACHE_DIR=mine) == mine


def test_cache_can_be_turned_off(tmp_path):
    assert _cache_dir_seen(tmp_path, LAYUP_JAX_CACHE="0") == "None"
    assert not (tmp_path / "layup_cache").exists()
