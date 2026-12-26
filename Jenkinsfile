pipeline {
    agent any

    tools {
        nodejs 'Node20'
    }

    environment {
        COMPOSE_FILE = 'docker-compose.prod.yml'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('CI: Backend Tests & Frontend Build') {
            parallel {
                stage('Backend Pytest') {
                    steps {
                        script {
                            if (isUnix()) {
                                sh '''
                                  python3 -m venv .venv
                                  . .venv/bin/activate
                                  pip install --upgrade pip
                                  pip install -r backend/requirements.txt
                                  pip install torch pandas matplotlib --index-url https://download.pytorch.org/whl/cpu || pip install torch pandas matplotlib
                                  pytest backend/tests/ tests/ --junitxml=results/junit-backend.xml -v
                                '''
                            } else {
                                powershell '''
                                  if (-not (Test-Path .venv)) { python -m venv .venv }
                                  .\\.venv\\Scripts\\python.exe -m pip install --upgrade pip
                                  .\\.venv\\Scripts\\python.exe -m pip install -r backend/requirements.txt
                                  .\\.venv\\Scripts\\python.exe -m pip install torch pandas matplotlib
                                  .\\.venv\\Scripts\\python.exe -m pytest backend/tests/ tests/ --junitxml=results/junit-backend.xml -v
                                '''
                            }
                        }
                    }
                    post {
                        always {
                            junit allowEmptyResults: true, testResults: 'results/junit-backend.xml'
                        }
                    }
                }

                stage('Frontend Build') {
                    steps {
                        dir('frontend') {
                            script {
                                if (isUnix()) {
                                    sh '''
                                      npm ci
                                      npm run build
                                    '''
                                } else {
                                    bat '''
                                      npm ci
                                      npm run build
                                    '''
                                }
                            }
                        }
                    }
                    post {
                        success {
                            archiveArtifacts artifacts: 'frontend/dist/**', allowEmptyArchive: true
                        }
                    }
                }
            }
        }

        stage('CD: Build & Deploy Containers (main)') {
            when {
                branch 'main'
            }
            steps {
                script {
                    if (isUnix()) {
                        sh 'docker compose -f $COMPOSE_FILE build'
                        sh 'docker compose -f $COMPOSE_FILE up -d'
                    } else {
                        powershell '''
                          docker info 2>$null | Out-Null
                          if ($LASTEXITCODE -eq 0) {
                            docker compose -f $env:COMPOSE_FILE build
                            docker compose -f $env:COMPOSE_FILE up -d
                          } else {
                            Write-Host "Docker Engine not running on Windows; skipping container deploy."
                          }
                        '''
                    }
                }
            }
        }
    }

    post {
        success {
            echo "AeroTwin CI/CD succeeded for ${env.BRANCH_NAME} (#${env.BUILD_NUMBER})"
        }
        failure {
            echo "AeroTwin CI/CD failed — check pytest or Vite build logs."
        }
    }
}
