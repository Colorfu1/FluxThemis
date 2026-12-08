"""Launch the native HandsOn CLI with worker-local rendering overrides."""

import os
import subprocess
import sys
from unittest.mock import patch

from .handson import (_NATIVE_MODULE, _RENDERER_GPU_ENV, _RENDERS_ENV,
                      NATIVE_RENDERS_PER_VIEW, validate_renders_per_view)


class _WorkerSubprocess:
    """Route the native supervisor's Kit worker through this module."""

    def __getattr__(self, name):
        return getattr(subprocess, name)

    def Popen(self, command, *args, **kwargs):  # noqa: N802
        if command[1:3] == ['-m', _NATIVE_MODULE] and '--worker' in command:
            python = [command[0], *(['-I'] if sys.flags.isolated else [])]
            command = [*python, '-m', __spec__.name, *command[3:]]
        return subprocess.Popen(command, *args, **kwargs)


def _set_camera_passes(cameras, passes):
    # The pinned native capture_one uses range(6) inside capture_split_views.
    # Scope the override to capture so the native RTX updates and readback run.
    capture_views = cameras.capture_split_views
    write_new = cameras.write_new

    def render_range(*args):
        if args == (NATIVE_RENDERS_PER_VIEW, ):
            return range(passes)
        return range(*args)

    def capture(*args, **kwargs):
        with patch.object(cameras, 'range', render_range, create=True):
            return capture_views(*args, **kwargs)

    def write_receipt(path, payload):
        if 'renders_per_view' in payload:
            payload = dict(payload, renders_per_view=passes)
        return write_new(path, payload)

    cameras.capture_split_views = capture
    cameras.write_new = write_receipt


def main():
    """Apply overrides inside the native worker process before Kit starts."""
    from handson.evaluation import cli

    if '--worker' not in sys.argv[1:]:
        with patch.object(cli, 'subprocess', _WorkerSubprocess()):
            cli.main()
        return

    from handson.evaluation import cameras, task_contracts

    passes = validate_renders_per_view(
        int(os.environ.get(_RENDERS_ENV, NATIVE_RENDERS_PER_VIEW)))
    if passes != NATIVE_RENDERS_PER_VIEW:
        _set_camera_passes(cameras, passes)
    gpu = os.environ.get(_RENDERER_GPU_ENV)
    if gpu:
        configure = task_contracts.configure

        def configure_gpu(*args, **kwargs):
            contract = configure(*args, **kwargs)
            # Native configure clears HANDSON_* before applying task controls.
            os.environ['HANDSON_ISAACSIM_RENDERER_GPU'] = gpu
            return contract

        task_contracts.configure = configure_gpu
    cli.main()


if __name__ == '__main__':
    main()
