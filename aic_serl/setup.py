from pathlib import Path

from setuptools import find_packages, setup
from setuptools.command.install import install


class InstallWithoutLegacyEntrypoints(install):
    """Remove stale scripts left by older aic_serl package builds."""

    legacy_modules = ("train_bc_aic", "train_hgdagger_aic")
    legacy_policy_modules = ("HilSerlTrainPolicy", "HilSerlEvalPolicy")
    legacy_reward_modules = ("sparse_success",)

    def run(self):
        super().run()
        self._remove_legacy_training_modules()
        self._remove_legacy_policy_modules()
        self._remove_legacy_reward_modules()
        self._remove_legacy_console_scripts()

    def _remove_legacy_training_modules(self):
        package_dir = Path(self.install_lib) / "aic_serl" / "training"
        pycache_dir = package_dir / "__pycache__"
        for module in self.legacy_modules:
            self._unlink(package_dir / f"{module}.py")
            if pycache_dir.exists():
                for pyc_path in pycache_dir.glob(f"{module}*.pyc"):
                    self._unlink(pyc_path)

    def _remove_legacy_policy_modules(self):
        package_dir = Path(self.install_lib) / "aic_serl" / "policies"
        pycache_dir = package_dir / "__pycache__"
        for module in self.legacy_policy_modules:
            self._unlink(package_dir / f"{module}.py")
            if pycache_dir.exists():
                for pyc_path in pycache_dir.glob(f"{module}*.pyc"):
                    self._unlink(pyc_path)

    def _remove_legacy_reward_modules(self):
        package_dir = Path(self.install_lib) / "aic_serl" / "rewards"
        pycache_dir = package_dir / "__pycache__"
        for module in self.legacy_reward_modules:
            self._unlink(package_dir / f"{module}.py")
            if pycache_dir.exists():
                for pyc_path in pycache_dir.glob(f"{module}*.pyc"):
                    self._unlink(pyc_path)

    def _remove_legacy_console_scripts(self):
        scripts_dir = Path(self.install_scripts)
        for module in self.legacy_modules:
            self._unlink(scripts_dir / module)

    @staticmethod
    def _unlink(path: Path):
        try:
            path.unlink()
        except FileNotFoundError:
            pass

package_name = "aic_serl"

setup(
    name=package_name,
    version="0.0.1",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="USTC AIC Team",
    maintainer_email="ustc@example.com",
    description="AIC integration scaffolding for HIL-SERL training and deployment.",
    license="Apache-2.0",
    extras_require={"test": ["pytest"]},
    cmdclass={"install": InstallWithoutLegacyEntrypoints},
    entry_points={
        "console_scripts": [
            "train_rlpd_aic = aic_serl.training.train_rlpd_aic:main",
            "aic_serl_wandb_diagnostics = aic_serl.training.wandb_diagnostics:main",
            "view_demo_aic = aic_serl.demos.demo_viewer:main",
            "preview_image_crop_aic = aic_serl.demos.image_crop_preview:main",
        ],
    },
)
