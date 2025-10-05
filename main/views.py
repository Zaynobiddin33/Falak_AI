from django.shortcuts import render, redirect
from django.http import JsonResponse
from django.views.decorators.csrf import csrf_exempt
from django.core.files.storage import default_storage
from django.core.files.base import ContentFile
import os
from uuid import uuid4
from .eval import evaluate_csv
from django.conf import settings
from django.http import FileResponse, Http404

# Create your views here.

def main(request):
    return render(request,'index1.html')

def upload(request):
    if request.method == "POST":
        uploaded_file = request.FILES.get("file")
        if not uploaded_file:
            return render(request, "upload.html", {"error": "No file uploaded."})

        # ✅ Create uploads dir inside MEDIA_ROOT
        upload_dir = os.path.join(settings.MEDIA_ROOT, "uploads")
        os.makedirs(upload_dir, exist_ok=True)

        # ✅ Generate a unique file name
        filename = f"{uuid4()}.csv"
        file_path = os.path.join(upload_dir, filename)

        # ✅ Save uploaded file
        with default_storage.open(file_path, 'wb+') as destination:
            for chunk in uploaded_file.chunks():
                destination.write(chunk)

        # ✅ Run your ML function that returns path to result file
        output_path = evaluate_csv(upload_dir+'/'+filename)
        pred_file = f'predicted_{filename}'

        return redirect("download", pred_file)

    return render(request, "upload.html")

def download(request, filename):
    # build full path safely
    file_path = os.path.join(settings.BASE_DIR, 'results', filename)
    # FileResponse streams the file efficiently
    return FileResponse(open(file_path, 'rb'), as_attachment=True, filename=filename)