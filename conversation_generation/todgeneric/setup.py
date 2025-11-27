from setuptools import find_packages, setup

setup(
    name="todgeneric",
    version="0.1.0",
    description="Task-Oriented Dialogue Generic Framework for conversation generation",
    packages=find_packages(),
    include_package_data=True,
    install_requires=[
        "litellm>=1.41.0",
        "openai>=1.13.3",
        "anthropic>=0.26.1",
        "google-generativeai>=0.5.4",
        "mistralai>=0.4.0",
        "pyyaml>=6.0",
        "requests>=2.31.0",
        "tenacity>=8.3.0",
        "termcolor>=2.4.0",
        "numpy>=1.26.4",
        "tqdm>=4.65.0",
    ],
)

