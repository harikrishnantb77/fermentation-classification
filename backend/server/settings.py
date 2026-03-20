"""
Django settings for fermentation prediction backend.
"""
import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SECRET_KEY = "django-insecure-fermentation-dev-key-change-in-production"

DEBUG = True

ALLOWED_HOSTS = ["*"]

INSTALLED_APPS = [
    "django.contrib.contenttypes",
    "corsheaders",
    "api",
]

MIDDLEWARE = [
    "corsheaders.middleware.CorsMiddleware",
    "django.middleware.common.CommonMiddleware",
]

ROOT_URLCONF = "server.urls"

# CORS — allow React dev server
CORS_ALLOW_ALL_ORIGINS = True

# No database needed — pure ML inference
DATABASES = {}

DEFAULT_AUTO_FIELD = "django.db.models.BigAutoField"

# Path to the root project directory (one level above backend/)
PROJECT_ROOT = BASE_DIR.parent
