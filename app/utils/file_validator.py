from fastapi import UploadFile
from app.core.config import settings
from app.core.exceptions import ValidationError

async def validate_file(file: UploadFile) -> None:
    if not file.filename:
        raise ValidationError("No filename")
    
    file_ext = file.filename.lower().split('.')[-1]
    if file_ext not in settings.ALLOWED_EXTENSIONS:
        raise ValidationError(f"Only {', '.join(settings.ALLOWED_EXTENSIONS)} files allowed")
    
    content = await file.read()
    await file.seek(0)
    
    if len(content) > settings.MAX_FILE_SIZE:
        raise ValidationError("File too large")
    
    if len(content) == 0:
        raise ValidationError("Empty file")