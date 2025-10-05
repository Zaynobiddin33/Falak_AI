from django.urls import path, include
from .views import *

urlpatterns = [
    path('', main, name = 'main'),
    path('upload/', upload, name = 'upload'),

    path('pre-download/<str:filename>/', pre_download, name='pre_download'),
    path('download/<str:filename>/', download, name='download'),
]