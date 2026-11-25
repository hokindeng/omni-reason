"""Install the maintained model, data and benchmark sources from a checkout."""
from pathlib import Path
from setuptools import setup, find_packages
from setuptools.command.build_py import build_py


class BuildOmni(build_py):
    # The paper owns this subset. Copy it only into the build output, so the
    # installed benchmark needs neither a checkout nor a second maintained list.
    def run(self):
        super().run()
        source = Path(__file__).parent / 'paper/inference/indexes/mini-common.json'
        target = Path(self.build_lib) / 'omni_benchmark/indexes/mini-common.json'
        self.mkpath(str(target.parent))
        self.copy_file(str(source), str(target))

    def get_outputs(self, include_bytecode=True):
        return super().get_outputs(include_bytecode) + [
            str(Path(self.build_lib) / 'omni_benchmark/indexes/mini-common.json')]


setup(
    packages=['omni_data', 'omni_benchmark'] + find_packages('model'),
    package_dir={'omni_data': 'toolkit/omni_data',
                 'omni_benchmark': 'benchmark', 'omni_reason': 'model/omni_reason'},
    cmdclass={'build_py': BuildOmni},
)
