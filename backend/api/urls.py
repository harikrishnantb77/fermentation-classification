from django.urls import path
from . import views

urlpatterns = [
    path("health/", views.health, name="health"),
    path("predict/", views.predict, name="predict"),
    path("classify/", views.classify, name="classify"),
    path("search/", views.search, name="search"),
    path("search-detailed/", views.search_detailed, name="search_detailed"),
]
