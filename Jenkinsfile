pipeline {
    agent any

    tools {
        nodejs 'Node20'
    }

    environment {
        PYTHON_BIN = 'python3'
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
                        sh '''
                          $PYTHON_BIN -m venv .venv
                          . .venv/bin/activate
                          pip install --upgrade pip
                          pip install -r backend/requirements.txt
                          pip install torch pandas matplotlib --index-url https://download.pytorch.org/whl/cpu || pip install torch pandas matplotlib
                          pytest backend/tests/ tests/ --junitxml=results/junit-backend.xml -v
                        '''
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
                            sh '''
                              npm ci
                              npm run build
                            '''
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
                sh 'docker compose -f $COMPOSE_FILE build'
                sh 'docker compose -f $COMPOSE_FILE up -d'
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
