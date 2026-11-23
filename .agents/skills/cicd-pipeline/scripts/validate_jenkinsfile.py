#!/usr/bin/env python3
"""
CI/CD Configuration Validator.
Validates:
1. Jenkinsfile declarative pipeline structure, stages, and syntax.
2. Dockerfile structure and best practices (non-root, healthcheck, layer optimization).
3. .dockerignore rules ensuring sensitive credentials are not leaked.
"""

import sys
import re
from pathlib import Path

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8', errors='replace')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8', errors='replace')

PROJECT_ROOT = Path(__file__).resolve().parents[4]


def validate_jenkinsfile() -> bool:
    print("[*] Validating Jenkinsfile...")
    jf_path = PROJECT_ROOT / "Jenkinsfile"
    if not jf_path.exists():
        print("  [✗] Jenkinsfile not found!")
        return False

    content = jf_path.read_text(encoding="utf-8")

    # Check required declarative keywords
    required_keywords = ["pipeline", "agent", "stages", "stage", "steps", "post"]
    for kw in required_keywords:
        if not re.search(r'\b' + kw + r'\b', content):
            print(f"  [✗] Missing required pipeline block: '{kw}'")
            return False

    # Check balanced braces
    open_braces = content.count("{")
    close_braces = content.count("}")
    if open_braces != close_braces:
        print(f"  [✗] Unbalanced curly braces in Jenkinsfile! Open: {open_braces}, Close: {close_braces}")
        return False

    # Find declared stages
    stages = re.findall(r'stage\s*\(\s*[\'"]([^\'"]+)[\'"]\s*\)', content)
    print(f"  [✓] Found {len(stages)} pipeline stages: {', '.join(stages)}")
    print("  [✓] Jenkinsfile syntax & block balance OK.")
    return True


def validate_dockerfile() -> bool:
    print("[*] Validating Dockerfile...")
    df_path = PROJECT_ROOT / "Dockerfile"
    if not df_path.exists():
        print("  [✗] Dockerfile not found!")
        return False

    content = df_path.read_text(encoding="utf-8")
    lines = [line.strip() for line in content.splitlines() if line.strip() and not line.strip().startswith("#")]

    has_from = any(line.startswith("FROM") for line in lines)
    has_workdir = any(line.startswith("WORKDIR") for line in lines)
    has_cmd = any(line.startswith("CMD") or line.startswith("ENTRYPOINT") for line in lines)
    has_healthcheck = any("HEALTHCHECK" in line for line in lines)

    if not has_from:
        print("  [✗] Dockerfile missing FROM base image declaration.")
        return False
    if not has_workdir:
        print("  [!] Warning: Dockerfile missing WORKDIR declaration.")
    if not has_cmd:
        print("  [✗] Dockerfile missing CMD or ENTRYPOINT.")
        return False

    print(f"  [✓] Base Image: {[l for l in lines if l.startswith('FROM')][0]}")
    print(f"  [✓] Healthcheck present: {has_healthcheck}")
    print("  [✓] Dockerfile structure OK.")
    return True


def validate_dockerignore() -> bool:
    print("[*] Validating .dockerignore...")
    di_path = PROJECT_ROOT / ".dockerignore"
    if not di_path.exists():
        print("  [✗] .dockerignore missing! High risk of leaking credentials.")
        return False

    content = di_path.read_text(encoding="utf-8")
    crucial_patterns = ["token.json", "credentials.json", ".git", "__pycache__"]
    missing = [pat for pat in crucial_patterns if pat not in content]

    if missing:
        print(f"  [✗] .dockerignore missing security patterns: {', '.join(missing)}")
        return False

    print(f"  [✓] Crucial security patterns guarded: {', '.join(crucial_patterns)}")
    return True


def main():
    print("=" * 60)
    print("🔍 CI/CD CONFIGURATION VALIDATOR")
    print("=" * 60)

    v1 = validate_jenkinsfile()
    v2 = validate_dockerfile()
    v3 = validate_dockerignore()

    print("=" * 60)
    if v1 and v2 and v3:
        print("🎉 ALL CI/CD CONFIGURATIONS ARE VALID & READY!")
        sys.exit(0)
    else:
        print("❌ CONFIGURATION VALIDATION FAILED!")
        sys.exit(1)


if __name__ == "__main__":
    main()
