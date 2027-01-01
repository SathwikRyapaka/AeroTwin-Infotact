pipeline {
    agent {
        node {
            label ''
            customWorkspace "E:/JenkinsWork/${env.BRANCH_NAME.replaceAll('[^a-zA-Z0-9._-]', '_')}"
        }
    }

    tools {
        nodejs 'Node'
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
                                  $ErrorActionPreference = "Stop"
                                  $env:PIP_CACHE_DIR = "E:\\jenkins-cache\\pip"
                                  New-Item -ItemType Directory -Force -Path "E:\\jenkins-cache" | Out-Null
                                  $py = (Get-Command python -ErrorAction SilentlyContinue | Select-Object -ExpandProperty Source -First 1)
                                  if (-not $py) {
                                    $py = Get-ChildItem "C:\\Users\\*\\AppData\\Local\\Programs\\Python\\Python*\\python.exe","C:\\Program Files\\Python*\\python.exe","C:\\Python*\\python.exe" -ErrorAction SilentlyContinue | Select-Object -ExpandProperty FullName -First 1
                                  }
                                  if (-not $py) { throw "Python executable not found on this Jenkins agent." }
                                  Write-Host "Using Python: $py"
                                  $branchSafe = ($env:BRANCH_NAME -replace '[^a-zA-Z0-9._-]', '_')
                                  $venvDir = "E:\\jenkins-cache\\venvs\\$branchSafe"
                                  if (-not (Test-Path "$venvDir\\Scripts\\pip.exe")) {
                                    if (Test-Path $venvDir) { Remove-Item $venvDir -Recurse -Force -ErrorAction SilentlyContinue }
                                    & $py -m venv --system-site-packages $venvDir
                                  }
                                  if (Test-Path "backend/requirements.txt") {
                                    $reqMarker = "$venvDir\\req_hash.txt"
                                    $reqHash = (Get-FileHash "backend/requirements.txt" -Algorithm SHA256).Hash
                                    $prevHash = if (Test-Path $reqMarker) { Get-Content $reqMarker -Raw } else { "" }
                                    if ($reqHash -ne $prevHash.Trim()) {
                                      & "$venvDir\\Scripts\\python.exe" -m pip install -q -r backend/requirements.txt
                                      & "$venvDir\\Scripts\\python.exe" -m pip install -q pytest-xdist
                                      $reqHash | Set-Content $reqMarker
                                    }
                                  }
                                  & "$venvDir\\Scripts\\python.exe" -m compileall -q backend/app backend/data backend/ml models
                                  if (Test-Path "backend/data/verify_reproducibility.py") {
                                    & "$venvDir\\Scripts\\python.exe" backend/data/verify_reproducibility.py | Out-Null
                                  }
                                  $testPaths = @()
                                  if (Test-Path "backend/tests") { $testPaths += "backend/tests/" }
                                  if (Test-Path "tests") { $testPaths += "tests/" }
                                  if ($testPaths.Count -gt 0) {
                                    & "$venvDir\\Scripts\\python.exe" -m pytest @testPaths -n auto --junitxml=results/junit-backend.xml -q
                                  } else {
                                    Write-Host "No test directories found on this branch; skipping pytest."
                                  }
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
                                      if not exist package.json (
                                        echo No package.json on this branch, skipping frontend build.
                                        exit /b 0
                                      )
                                      set npm_config_cache=E:\\jenkins-cache\\npm
                                      if exist package-lock.json (
                                        call npm ci
                                      ) else (
                                        call npm install
                                      )
                                      call npm run build
                                    '''
                                }
                            }
                        }
                    }
                    post {
                        success {
                            archiveArtifacts artifacts: 'frontend/dist/**', allowEmptyArchive: true
                        }
                        always {
                            script {
                                if (!isUnix()) {
                                    bat 'if exist frontend\\node_modules rmdir /s /q frontend\\node_modules'
                                }
                            }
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
                          cmd /c "docker info >nul 2>&1"
                          if ($LASTEXITCODE -eq 0) {
                            docker compose -f $env:COMPOSE_FILE build
                            docker compose -f $env:COMPOSE_FILE up -d
                          } else {
                            Write-Host "Docker Engine not running on Windows; skipping container deploy."
                            exit 0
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
