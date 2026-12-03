"""Compatibility routes; ownership policy lives in the core gallery."""
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from easydiffusion import kiosk
from easydiffusion.gallery import (DEFAULT_PAGE_SIZE, get_settings, save_settings,
    list_images, resolve_gallery_file, delete_file, create_thumbnail, file_media_type)


def owner(request: Request):
    user = getattr(request.state, "user", None)
    if not user or kiosk.enabled():
        raise HTTPException(403, "Gallery account required.")
    return user["id"]


router = APIRouter()
NOCACHE_HEADERS = {"Cache-Control": "no-cache, no-store, must-revalidate", "Pragma": "no-cache", "Expires": "0"}


@router.get("/gallery/settings")
@router.get("/gallery-plugin/settings", include_in_schema=False)
def gallery_settings_get(request: Request):
    return JSONResponse(get_settings(owner(request)), headers=NOCACHE_HEADERS)

@router.post("/gallery/settings")
@router.post("/gallery-plugin/settings", include_in_schema=False)
def gallery_settings_save(payload: dict, request: Request):
    owner(request)
    return JSONResponse(save_settings(payload), headers=NOCACHE_HEADERS)

@router.get("/gallery/images")
@router.get("/gallery-plugin/images", include_in_schema=False)
def gallery_images(request: Request, page: int = 1, page_size: int = DEFAULT_PAGE_SIZE):
    return JSONResponse(list_images(owner(request), page, page_size), headers=NOCACHE_HEADERS)

@router.get("/gallery/file/{relative_path:path}")
@router.get("/gallery-plugin/file/{relative_path:path}", include_in_schema=False)
def gallery_file(relative_path: str, request: Request):
    path = resolve_gallery_file(owner(request), relative_path)
    return FileResponse(
        path,
        media_type=file_media_type(path),
        headers={"Cache-Control": "private, no-store"},
    )

@router.delete("/gallery/file/{relative_path:path}")
@router.delete("/gallery-plugin/file/{relative_path:path}", include_in_schema=False)
def gallery_delete_file(relative_path: str, request: Request):
    return JSONResponse(delete_file(owner(request), relative_path), headers=NOCACHE_HEADERS)

@router.get("/gallery/thumb/{relative_path:path}")
@router.get("/gallery-plugin/thumb/{relative_path:path}", include_in_schema=False)
def gallery_thumbnail(relative_path: str, request: Request):
    source = resolve_gallery_file(owner(request), relative_path)
    thumbnail = create_thumbnail(source)
    media_type = "image/jpeg" if thumbnail != source else file_media_type(source)
    return FileResponse(
        thumbnail,
        media_type=media_type,
        headers={"Cache-Control": "private, no-store"},
    )

