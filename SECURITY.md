# Security Policy

## Reporting a Vulnerability

Please **do not** open a public GitHub issue for security vulnerabilities.

Use GitHub's private vulnerability reporting for this repository if enabled: open the **Security** tab and choose **Report a vulnerability**. If private reporting is unavailable, contact the repository maintainer privately via GitHub.

When reporting, include:

- A clear description of the issue and affected component (`src/loop_slm/`, `scripts/`, `notebooks/`, etc.).
- Minimal reproduction steps with synthetic data (never real credentials, private datasets, or restricted model weights).
- Impact assessment (e.g., unsafe checkpoint deserialization, dependency vulnerability, or unintended file write).
- Any suggested fix or mitigation.

## Supported Versions

Security fixes are applied on the latest `main` branch.

## Research & Data Safety Notes

- Never commit API keys, Hugging Face tokens, cloud credentials, or raw/restricted datasets to this repository.
- Only load checkpoints and datasets from trusted sources (checkpoint loading executes PyTorch deserialization).
