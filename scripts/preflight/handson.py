"""Validate the native HandsOn PhysX runtime, protocol and benchmark assets."""

import importlib.metadata
import shutil
import sys
from pathlib import Path

# HandsOn path tracing enables the OptiX denoiser and keeps only its output.
# Without the driver's weights Kit renders undenoised frames without failing.
OPTIX_WEIGHTS = Path('/usr/share/nvidia/nvoptix.bin')


def check_denoiser(path=OPTIX_WEIGHTS):
    """Require the OptiX denoiser weights shipped with the host driver."""
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError(
            f'HandsOn rendering requires the OptiX denoiser weights {path} '
            'from the NVIDIA driver package matching the host driver')
    return str(path)


def check_environment():
    """Verify the installed simulator, suite interfaces and assets."""
    from handson.evaluation import leaderboard, suite
    from handson.robots.assets import PACKAGE_ROOT, require_benchmark_assets
    from handson.sim.isaaclab.render_assets import validate_assets

    if sys.version_info[:2] != (3, 11):
        raise RuntimeError('HandsOn PhysX requires Python 3.11')
    packages = {
        p: importlib.metadata.version(p)
        for p in ('isaacsim', 'isaaclab')
    }
    if packages != dict(isaacsim='5.1.0.0', isaaclab='0.54.2'):
        raise RuntimeError(
            f'HandsOn requires Isaac Sim 5.1 / Lab 2.3.2: {packages}')
    if shutil.which('ffmpeg') is None:
        raise RuntimeError('HandsOn requires ffmpeg on PATH')
    denoiser = check_denoiser()
    required_lb = ('manifest', 'public_seed', 'trial_dir', 'attempt_dirs',
                   'attempt_complete', 'attempt_state', 'collect_row', 'score')
    required_suite = ('_prepare_run', '_summarize', 'run_record')
    if (getattr(leaderboard, 'PROTOCOL', None) != 'handson-eval-v1'
            or not all(hasattr(leaderboard, name) for name in required_lb)
            or not all(hasattr(suite, name) for name in required_suite)):
        raise RuntimeError(
            'Incompatible HandsOn evaluation suite; install a compatible '
            'version with scripts/install_handson.sh')
    require_benchmark_assets()
    roots = {'assets': str(PACKAGE_ROOT / 'assets')}
    rendering = validate_assets()
    if rendering != (PACKAGE_ROOT / 'assets/rendering').resolve():
        roots['rendering'] = str(rendering)
    return dict(
        status='ok',
        python=sys.version,
        packages=packages,
        optix_denoiser=denoiser,
        asset_roots=roots,
        coverage='Python and simulator package versions; '
        'OptiX denoiser weights; suite protocol interfaces; '
        'assets hashed by recovery; not repository sources')


if __name__ == '__main__':
    import json

    # A direct script invocation puts this handson.py ahead of the package.
    if sys.path and sys.path[0] == str(Path(__file__).resolve().parent):
        sys.path.pop(0)
    print(json.dumps(check_environment()))
