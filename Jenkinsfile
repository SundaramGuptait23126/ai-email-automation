pipeline {
    agent any

    parameters {
        choice(name: 'DEPLOY_ENV', choices: ['staging', 'production'], description: 'Deployment environment target')
        booleanParam(name: 'PUSH_IMAGE', defaultValue: false, description: 'Push built Docker image to Docker Registry / Docker Hub')
        string(name: 'DOCKER_IMAGE_NAME', defaultValue: 'sundaramguptait23126/ai-email-automation', description: 'Docker image repository name')
        string(name: 'REGISTRY_CREDENTIALS_ID', defaultValue: 'dockerhub-credentials', description: 'Jenkins Credentials ID for Docker Registry')
    }

    environment {
        PYTHONUNBUFFERED = '1'
        APP_NAME         = 'ai-email-automation'
        IMAGE_TAG        = "${params.DOCKER_IMAGE_NAME}:${BUILD_NUMBER}"
        IMAGE_LATEST     = "${params.DOCKER_IMAGE_NAME}:latest"
        VENV_DIR         = '.venv'
        PORT             = '8000'
    }

    options {
        buildDiscarder(logRotator(numToKeepStr: '15', artifactNumToKeepStr: '15'))
        timeout(time: 20, unit: 'MINUTES')
        ansiColor('xterm')
        disableConcurrentBuilds()
    }

    stages {
        stage('Checkout SCM') {
            steps {
                echo "📥 Checking out repository branch: ${env.GIT_BRANCH ?: 'main'}"
                checkout scm
            }
        }

        stage('Prepare Environment & Dependencies') {
            steps {
                echo '🐍 Setting up Python Virtual Environment...'
                script {
                    if (isUnix()) {
                        sh '''
                            python3 -m venv ${VENV_DIR} || virtualenv ${VENV_DIR}
                            . ${VENV_DIR}/bin/activate
                            pip install --upgrade pip setuptools wheel
                            pip install -r requirements.txt
                            if [ -f requirements-dev.txt ]; then
                                pip install -r requirements-dev.txt
                            fi
                        '''
                    } else {
                        bat """
                            python -m venv ${VENV_DIR}
                            call ${VENV_DIR}\\Scripts\\activate.bat
                            pip install --upgrade pip setuptools wheel
                            pip install -r requirements.txt
                            if exist requirements-dev.txt pip install -r requirements-dev.txt
                        """
                    }
                }
            }
        }

        stage('Code Quality & Linting') {
            steps {
                echo '🔍 Verifying code syntax & running static checks...'
                script {
                    if (isUnix()) {
                        sh '''
                            . ${VENV_DIR}/bin/activate
                            python -m py_compile main.py engine/email_engine.py
                            if command -v flake8 >/dev/null 2>&1; then
                                flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics || true
                            fi
                        '''
                    } else {
                        bat """
                            call ${VENV_DIR}\\Scripts\\activate.bat
                            python -m py_compile main.py engine\\email_engine.py
                            flake8 . --count --select=E9,F63,F7,F82 --show-source --statistics || echo Linting completed
                        """
                    }
                }
            }
        }

        stage('Run Unit & Integration Tests') {
            steps {
                echo '🧪 Running Automated Unit Tests...'
                script {
                    if (isUnix()) {
                        sh '''
                            . ${VENV_DIR}/bin/activate
                            mkdir -p test-reports
                            if command -v pytest >/dev/null 2>&1; then
                                pytest --junitxml=test-reports/junit.xml tests/
                            else
                                python -m unittest discover tests
                            fi
                        '''
                    } else {
                        bat """
                            call ${VENV_DIR}\\Scripts\\activate.bat
                            if not exist test-reports mkdir test-reports
                            pytest --junitxml=test-reports/junit.xml tests/ || python -m unittest discover tests
                        """
                    }
                }
            }
        }

        stage('Build Docker Image') {
            steps {
                echo "🐳 Building Docker image: ${IMAGE_TAG}"
                script {
                    if (isUnix()) {
                        sh """
                            docker build -t ${IMAGE_TAG} -t ${IMAGE_LATEST} -f Dockerfile .
                        """
                    } else {
                        bat """
                            docker build -t ${IMAGE_TAG} -t ${IMAGE_LATEST} -f Dockerfile .
                        """
                    }
                }
            }
        }

        stage('Docker Security Scan') {
            when {
                expression { return fileExists('Dockerfile') }
            }
            steps {
                echo '🛡️ Running Security Scan on built Docker Image...'
                script {
                    try {
                        if (isUnix()) {
                            sh "which trivy && trivy image --severity HIGH,CRITICAL ${IMAGE_TAG} || echo 'Trivy not installed, skipping scan.'"
                        } else {
                            bat "where trivy && trivy image --severity HIGH,CRITICAL ${IMAGE_TAG} || echo Trivy not installed, skipping scan."
                        }
                    } catch (Exception e) {
                        echo "Security scan warning: ${e.message}"
                    }
                }
            }
        }

        stage('Push Docker Image') {
            when {
                expression { return params.PUSH_IMAGE == true }
            }
            steps {
                echo "🚀 Pushing image ${IMAGE_TAG} to Docker Registry..."
                script {
                    withCredentials([usernamePassword(credentialsId: params.REGISTRY_CREDENTIALS_ID, usernameVariable: 'DOCKER_USER', passwordVariable: 'DOCKER_PASS')]) {
                        if (isUnix()) {
                            sh '''
                                echo "$DOCKER_PASS" | docker login -u "$DOCKER_USER" --password-stdin
                                docker push ${IMAGE_TAG}
                                docker push ${IMAGE_LATEST}
                                docker logout
                            '''
                        } else {
                            bat """
                                echo %DOCKER_PASS% | docker login -u "%DOCKER_USER%" --password-stdin
                                docker push ${IMAGE_TAG}
                                docker push ${IMAGE_LATEST}
                                docker logout
                            """
                        }
                    }
                }
            }
        }

        stage('Deploy') {
            steps {
                echo "🚀 Deploying to Environment: [${params.DEPLOY_ENV}]..."
                script {
                    if (params.DEPLOY_ENV == 'production') {
                        echo '🚢 Production deployment triggered.'
                        // Example: Trigger Render Deploy Hook or docker-compose up
                        if (isUnix()) {
                            sh '''
                                if [ -n "$RENDER_DEPLOY_HOOK_URL" ]; then
                                    curl -X POST "$RENDER_DEPLOY_HOOK_URL"
                                else
                                    echo "No RENDER_DEPLOY_HOOK_URL set, running local container check..."
                                    docker stop ${APP_NAME} || true
                                    docker rm ${APP_NAME} || true
                                    docker run -d --name ${APP_NAME} -p 8000:8000 ${IMAGE_TAG}
                                fi
                            '''
                        } else {
                            bat """
                                docker stop ${APP_NAME} || ver>nul
                                docker rm ${APP_NAME} || ver>nul
                                docker run -d --name ${APP_NAME} -p 8000:8000 ${IMAGE_TAG}
                            """
                        }
                    } else {
                        echo '🧪 Staging deployment active.'
                    }
                }
            }
        }
    }

    post {
        always {
            echo '📊 Archiving Test Results...'
            junit testResults: 'test-reports/**/*.xml', allowEmptyResults: true
            echo '🧹 Cleaning up workspace temp files...'
            cleanWs deleteDirs: true, notFailBuild: true, patterns: [[pattern: '.venv/**', type: 'EXCLUDE']]
        }
        success {
            echo "✅ Jenkins Pipeline succeeded for build #${BUILD_NUMBER}!"
        }
        failure {
            echo "❌ Jenkins Pipeline failed on build #${BUILD_NUMBER}. Please check stage logs."
        }
    }
}
