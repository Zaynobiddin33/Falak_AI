from django.urls import path, include
from .views import *

urlpatterns = [
    path('', main, name = 'main'),
    path('upload/', upload, name = 'upload'),
    path('download/<str:filename>/', download, name='download')
]