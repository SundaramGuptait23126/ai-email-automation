# Jenkins Server & Pipeline Configuration Guide

This guide details how to install, configure, and connect Jenkins to this AI automation repository.

---

## 1. Prerequisites & Required Jenkins Plugins

Ensure your Jenkins controller/agent has Docker and Python 3.11+ installed.

### Essential Jenkins Plugins
Go to **Manage Jenkins** ➔ **Plugins** ➔ **Available plugins** and install:
- **Pipeline** (Workflow Aggregator)
- **Git Plugin**
- **Docker Pipeline** / **Docker Plugin**
- **Credentials Binding Plugin**
- **JUnit Plugin** (for publishing test result charts)
- **AnsiColor Plugin** (for colored terminal logs)

---

## 2. Setting Up Credentials in Jenkins

Go to **Manage Jenkins** ➔ **Credentials** ➔ **System** ➔ **Global credentials** ➔ **Add Credentials**:

1. **Docker Hub / Container Registry**:
   - **Kind**: Username with password
   - **Username**: Your Docker Hub username (e.g. `sundaramguptait23126`)
   - **Password**: Docker Hub Personal Access Token (PAT)
   - **ID**: `dockerhub-credentials` (matches `params.REGISTRY_CREDENTIALS_ID` in `Jenkinsfile`)

2. **Render Deploy Hook / Webhook (Optional for Production Deploy)**:
   - **Kind**: Secret text
   - **Secret**: Your Render Deploy Hook URL
   - **ID**: `RENDER_DEPLOY_HOOK_URL`

---

## 3. Creating the Pipeline Job

1. From the Jenkins Home screen, click **New Item**.
2. Enter name: `ai-email-automation-ci`.
3. Select **Pipeline** and click **OK**.
4. In the **General** tab:
   - Check **This project is parameterized** (parameters will auto-populate from `Jenkinsfile` after the first run).
5. In **Build Triggers**:
   - Check **GitHub hook trigger for GITScm polling** (or Poll SCM `H/5 * * * *` if no public IP).
6. In **Pipeline**:
   - **Definition**: `Pipeline script from SCM`
   - **SCM**: `Git`
   - **Repository URL**: `https://github.com/SundaramGuptait23126/ai-email-automation.git`
   - **Branch Specifier**: `*/main`
   - **Script Path**: `Jenkinsfile`
   - **Lightweight checkout**: Checked
7. Click **Save**.

---

## 4. GitHub Webhook Setup (Auto Build on Push)

1. Open your repository on GitHub: `https://github.com/SundaramGuptait23126/ai-email-automation`.
2. Go to **Settings** ➔ **Webhooks** ➔ **Add webhook**.
3. **Payload URL**: `http://<YOUR_JENKINS_HOST>:8080/github-webhook/`
4. **Content type**: `application/json`
5. **Which events**: `Just the push event` (or PR events)
6. Click **Add webhook**.

Now, every `git push` to `main` will automatically trigger the Jenkins CI/CD pipeline!
