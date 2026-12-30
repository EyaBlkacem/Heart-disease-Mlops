
pipeline {
    agent any

    triggers {
        githubPush()
    }

    environment {
        IMAGE_NAME = 'heart-disease-api'
        MLFLOW_TRACKING_URI = 'sqlite:///mlflow.db'
        PYTHON_IMAGE = 'python:3.11-slim'
        JENKINS_VOLUME = 'jenkins_jenkins-data'
        PROJECT_DIR = '/jenkins_home/workspace/Heart Disease CI-CD'
    }

    stages {
        stage('Checkout') {
            steps {
                checkout scm
            }
        }

        stage('Install dependencies') {
            steps {
                sh '''
                    docker run --rm \
                      --user "$(id -u):$(id -g)" \
                      -e HOME=/tmp \
                      -v "$JENKINS_VOLUME:/jenkins_home" \
                      -w "$PROJECT_DIR" \
                      "$PYTHON_IMAGE" \
                      sh -c "python -m venv venv && venv/bin/python -m pip install --upgrade pip && venv/bin/python -m pip install -r requirements-dev.txt"
                '''
            }
        }

        stage('Train and register') {
            steps {
                sh '''
                    docker run --rm \
                      --user "$(id -u):$(id -g)" \
                      -e HOME=/tmp \
                      -v "$JENKINS_VOLUME:/jenkins_home" \
                      -w "$PROJECT_DIR" \
                      -e MLFLOW_TRACKING_URI="$MLFLOW_TRACKING_URI" \
                      "$PYTHON_IMAGE" \
                      venv/bin/python -m ci.entrainer_ci
                '''
            }
        }

        stage('Tests') {
            steps {
                sh '''
                    docker run --rm \
                      --user "$(id -u):$(id -g)" \
                      -e HOME=/tmp \
                      -v "$JENKINS_VOLUME:/jenkins_home" \
                      -w "$PROJECT_DIR" \
                      "$PYTHON_IMAGE" \
                      venv/bin/python -m pytest tests/ -v --junitxml=rapport.xml
                '''
            }
            post {
                always {
                    junit allowEmptyResults: true, testResults: 'rapport.xml'
                }
            }
        }

        stage('Build Docker image') {
            steps {
                sh '''
                    docker build -f docker/Dockerfile \
                      -t "$IMAGE_NAME:$BUILD_NUMBER" .
                '''
            }
        }

        stage('Publish to GHCR') {
            when {
                branch 'develop'
            }
            steps {
                withCredentials([usernamePassword(
                    credentialsId: 'github-pat',
                    usernameVariable: 'GH_USER',
                    passwordVariable: 'GH_TOKEN'
                )]) {
                    sh '''
                        echo "$GH_TOKEN" | docker login ghcr.io \
                          -u "$GH_USER" --password-stdin

                        OWNER=$(echo "$GH_USER" | tr '[:upper:]' '[:lower:]')
                        IMAGE="ghcr.io/$OWNER/heart-disease-mlops:jenkins-$BUILD_NUMBER"

                        docker tag "$IMAGE_NAME:$BUILD_NUMBER" "$IMAGE"
                        docker push "$IMAGE"
                    '''
                }
            }
            post {
                always {
                    sh 'docker logout ghcr.io || true'
                }
            }
        }
    }

    post {
        success {
            echo 'Pipeline Jenkins terminee avec succes.'
        }
        failure {
            echo 'Echec de la pipeline Jenkins : consulter les logs.'
        }
    }
}
