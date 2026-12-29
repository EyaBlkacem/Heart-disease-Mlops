
pipeline {
    agent any

    stages {
        stage('Checkout') {
            steps {
                echo 'Recuperation du code source , Test Webhook GitHub'
                checkout scm
            }
        }

        stage('Install Dependencies') {
            steps {
                echo 'Installation des dependances Python'
                sh '''
                    python3 -m venv .venv
                    .venv/bin/python -m pip install --upgrade pip
                    .venv/bin/python -m pip install -r requirements.txt
                    .venv/bin/python -m pip install pytest httpx
                '''
            }
        }

        stage('Run Tests') {
            steps {
                echo 'Execution des tests'
                sh '.venv/bin/python -m pytest tests/ -v'
            }
        }

        stage('Build Docker Image') {
            steps {
                echo 'Construction de l image Docker'
                sh 'docker build -t heart-disease-api:latest .'
            }
        }
    }

    post {
        success {
            echo 'Pipeline executee avec succes !'
        }
        failure {
            echo 'Echec de la pipeline.'
        }
    }
}
