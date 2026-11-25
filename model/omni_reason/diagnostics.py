"""Inspect local inference dependencies without loading weights or contacting HF."""
import importlib
import importlib.metadata
import platform
import sys


def doctor():
    packages = {}
    errors = []
    # Derive required packages from installed metadata: one dependency definition.
    try:
        requirements = importlib.metadata.requires('omni-reason-source') or []
        from packaging.requirements import Requirement
        for raw in requirements:
            requirement = Requirement(raw)
            if requirement.marker and not requirement.marker.evaluate({'extra': 'model'}):
                continue
            try:
                version = importlib.metadata.version(requirement.name)
                packages[requirement.name] = version
                if requirement.specifier and version not in requirement.specifier:
                    errors.append(f'{requirement.name} {version} does not match {requirement.specifier}')
            except importlib.metadata.PackageNotFoundError:
                errors.append(f'Missing package: {requirement.name}')
    except (importlib.metadata.PackageNotFoundError, ImportError):
        errors.append('Install this package in the model environment: python -m pip install -e ".[model]"')
    cuda = {}
    try:
        torch = importlib.import_module('torch')
        cuda['available'] = torch.cuda.is_available()
        if cuda['available']:
            device = torch.cuda.get_device_properties(0)
            cuda.update(device=device.name, memory_gib=round(device.total_memory / 2**30, 1))
        else:
            errors.append('CUDA is unavailable. Use a CUDA GPU and the model environment.')
        # Import the actual pipeline to catch missing transitive dependencies.
        importlib.import_module('omni_reason.pipeline')
    except (ImportError, OSError, RuntimeError) as exc:
        errors.append(f'Cannot load inference dependencies: {exc}')
    return {
        'status': 'FAIL' if errors else 'PASS',
        'python': platform.python_version(), 'executable': sys.executable,
        'packages': packages, 'cuda': cuda, 'errors': errors,
        'help': 'model/README.md',
        'scope': 'Dependencies and CUDA only; no weights loaded, no memory-capacity or task-quality guarantee.',
    }
