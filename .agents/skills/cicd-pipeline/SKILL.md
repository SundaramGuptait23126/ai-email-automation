---
name: cicd-pipeline
description: >-
  Provides end-to-end automation, testing, validation, and execution procedures for CI/CD pipelines
  (Jenkins, Docker, GitHub Actions) in this AI automation workspace.
  Use when the user asks to run, test, validate, debug, or deploy CI/CD pipelines, Jenkinsfile,
  Docker containers, or pre-commit integration test suites.
---

# CI/CD Pipeline Automation Skill

This skill guides the agent in running, validating, testing, and debugging the Continuous Integration and Continuous Deployment (CI/CD) pipelines for the AI Email Automation project.

---

## 🛠️ Quick Capabilities

- **Local Pipeline Simulation**: Runs all pipeline stages (Linting, Tests, Docker check) locally in seconds without triggering remote Jenkins.
- **Syntax & Security Validation**: Validates `Jenkinsfile`, `Dockerfile`, and `.dockerignore` for structure, best practices, and secrets leakage.
- **Automated Test Suite**: Executes unit and integration test suites using `pytest` or Python `unittest` with JUnit XML generation.
- **Deployment Management**: Manages Docker image building, tagging, and deployment triggers.

---

## 📋 Standard Workflows

### 1. Run Pre-Flight Local CI/CD Pipeline
Before pushing any code to GitHub or triggering Jenkins, always run the local pipeline simulation:

```bash
python .agents/skills/cicd-pipeline/scripts/run_pipeline_local.py
```
*If Docker daemon is not active locally, add `--skip-docker`:*
```bash
python .agents/skills/cicd-pipeline/scripts/run_pipeline_local.py --skip-docker
```

### 2. Validate CI/CD Configuration Files
To verify that `Jenkinsfile`, `Dockerfile`, and `.dockerignore` are structurally intact and secure:

```bash
python .agents/skills/cicd-pipeline/scripts/validate_jenkinsfile.py
```

### 3. Run Automated Unit & API Tests
To execute the test suite independently:

```bash
# Standard unittest (built-in, zero dependencies required)
python -m unittest discover tests

# Or with pytest and JUnit XML output (if pytest is installed)
pytest --junitxml=test-reports/junit.xml tests/
```

### 4. Build and Test Docker Container
To test the Docker container build and run a containerized health check:

```bash
# Build image
docker build -t ai-email-automation:local .

# Run container in background
docker run -d --name ai-email-test -p 8000:8000 ai-email-automation:local

# Verify health endpoint
curl http://localhost:8000/

# Cleanup
docker stop ai-email-test && docker rm ai-email-test
```

---

## 📚 Reference Documentation

- [Jenkins Server & Pipeline Setup](references/jenkins_setup.md): Complete setup for Jenkins jobs, plugins, Docker Hub credentials, and GitHub webhooks.
- [CI/CD Troubleshooting Guide](references/troubleshooting.md): Solutions for Docker daemon permissions, missing test reports, and environment errors.
