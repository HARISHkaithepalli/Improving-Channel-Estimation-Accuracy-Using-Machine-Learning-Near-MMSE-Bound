#!/usr/bin/env python
"""
setup.py - Package installation script for ML Channel Estimation project
"""

from setuptools import setup, find_packages

with open("README.md", "r", encoding="utf-8") as fh:
    long_description = fh.read()

with open("requirements.txt", "r", encoding="utf-8") as fh:
    requirements = [line.strip() for line in fh if line.strip() and not line.startswith("#")]

setup(
    name="ml-channel-estimation",
    version="1.0.0",
    author="Your Name",
    author_email="your.email@example.com",
    description="Machine Learning based Channel Estimation Approaching MMSE Bound",
    long_description=long_description,
    long_description_content_type="text/markdown",
    url="https://github.com/yourusername/ml-channel-estimation",
    packages=find_packages(),
    classifiers=[
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.8",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "License :: OSI Approved :: MIT License",
        "Operating System :: OS Independent",
        "Development Status :: 4 - Beta",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
    ],
    python_requires=">=3.8",
    install_requires=requirements,
    entry_points={
        "console_scripts": [
            "ml-channel-train=scripts.train:main",
            "ml-channel-eval=scripts.evaluate:main",
            "ml-channel-predict=scripts.predict:main",
        ],
    },
    include_package_data=True,
    zip_safe=False,
)