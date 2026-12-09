from setuptools import setup, find_packages

setup(
    name="ibex_aligner",
    version="0.1.0",
    description=(
        "3D volumetric registration for iterative IBEX staining rounds "
        "(.IMS files)"
    ),
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "numpy>=1.24",
        "scipy>=1.10",
        "h5py>=3.8",
        "SimpleITK>=2.3",
        "tifffile>=2023.1",
        "scikit-image>=0.21",
        "click>=8.0",
    ],
    extras_require={
        "gpu": ["cupy-cuda12x", "cucim"],
        "cpd": ["pycpd"],
        "syn": ["dipy>=1.7"],
        "viz": ["napari[all]"],
        "all": [
            "cupy-cuda12x", "cucim", "pycpd",
            "dipy>=1.7", "napari[all]",
        ],
    },
    entry_points={
        "console_scripts": [
            "ibex-align=ibex_aligner.cli:main",
        ],
    },
)
