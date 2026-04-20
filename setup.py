from setuptools import setup, find_packages

setup(
    name="vit-segmentation",
    version="1.0.0",
    description="Swin-UNet for multi-class medical image segmentation",
    author="Ankitha Gangavarapu",
    packages=find_packages(exclude=["tests*"]),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.1.0",
        "numpy>=1.24.0",
    ],
    extras_require={
        "medical": ["monai>=1.3.0", "nibabel>=5.0.0"],
        "viz":     ["matplotlib>=3.7.0", "Pillow>=10.0.0"],
        "metrics": ["scipy>=1.11.0"],
        "tracking":["wandb>=0.16.0"],
        "dev":     ["pytest>=7.4.0", "pytest-cov>=4.0.0"],
    },
)
