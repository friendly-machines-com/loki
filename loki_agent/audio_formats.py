MEDIA_TYPES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "m4a": "audio/mp4",
    "ogg": "audio/ogg",
    "webm": "audio/webm",
}


def format_for_media_type(media_type):
    return next((kind for kind, mime in MEDIA_TYPES.items() if mime == media_type), None)
