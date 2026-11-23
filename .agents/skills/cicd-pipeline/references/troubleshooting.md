# CI/CD Pipeline Troubleshooting Guide

Common issues and solutions encountered when running Jenkins pipelines with Docker and Python.

---

## 1. Permission Denied on Docker Daemon (`/var/run/docker.sock`)
- **Symptom**: `Got permission denied while trying to connect to the Docker daemon socket`.
- **Fix**: Add the `jenkins` user to the `docker` group on the host:
  ```bash
  sudo usermod -aG docker jenkins
  sudo systemctl restart jenkins
  ```

## 2. Docker Config Error on Windows
- **Symptom**: `WARNING: Error loading config file: ... open config.json: Access is denied.`
- **Fix**: Check permissions on `~/.docker/config.json` or run Jenkins agent with administrative permissions.

## 3. Unit Tests Fail in CI
- **Symptom**: `ModuleNotFoundError: No module named 'engine'`.
- **Fix**: Ensure `PYTHONPATH` includes the repository root, or that test files insert `PROJECT_ROOT` into `sys.path`. This is already handled in all `tests/` files.

## 4. JUnit Test Report Not Found
- **Symptom**: `No test report files were found. Configuration error?`
- **Fix**: In `Jenkinsfile`, `allowEmptyResults: true` is enabled on the `junit` step so builds don't fail if tests were executed with unittest fallback. Ensure `test-reports/` directory is created before running pytest.
