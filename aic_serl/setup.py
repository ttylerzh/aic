from setuptools import find_packages, setup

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
    entry_points={
        "console_scripts": [
            "train_rlpd_aic = aic_serl.training.train_rlpd_aic:main",
            "train_bc_aic = aic_serl.training.train_bc_aic:main",
            "train_hgdagger_aic = aic_serl.training.train_hgdagger_aic:main",
            "view_demo_aic = aic_serl.demos.demo_viewer:main",
        ],
    },
)
