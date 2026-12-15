"""Local attachments staged for a later prompt.

Both fronts stage files via /image and /audio. Read returns them during a
tool continuation. All three use the same bounded, signature-checked encoding;
Read supplies its own acquired snapshot so its file observation describes the
exact bytes sent to the model, not a second lookup of a potentially changed file.
"""

from __future__ import annotations

import base64
import os
import stat
from dataclasses import dataclass

from . import audio_formats


ATTACHMENT_MAX_BYTES = 20 * 1024 * 1024


class AttachmentError(ValueError):
    pass


@dataclass(frozen=True)
class StagedAttachment:
    path: str
    media_type: str
    encoded_data: str
    byte_size: int

    @property
    def kind(self):
        return self.media_type.partition('/')[0]

    def content_block(self, *, allowed_audio=None) -> dict:
        source = {"type": "base64", "data": self.encoded_data}
        if self.kind == "audio":
            source["format"] = audio_formats.format_for_media_type(self.media_type)
            # The user can change connections after staging a recording.
            if allowed_audio is not None:
                require_audio(allowed_audio, source["format"])
        else:
            source["media_type"] = self.media_type
        return {"type": self.kind, "source": source}


def require_audio(allowed, kind=None):
    if not allowed:
        raise AttachmentError("The selected connection does not advertise usable audio input.")
    if kind is not None and kind not in allowed:
        raise AttachmentError("This connection accepts audio in these formats: " + ", ".join(sorted(allowed)))


def audio_attachment_from_bytes(path, data, allowed, *, max_bytes=None):
    require_audio(allowed)
    limit = ATTACHMENT_MAX_BYTES if max_bytes is None else max_bytes
    if len(data) > limit:
        raise AttachmentError(f"audio exceeds the {limit}-byte maximum")
    try:
        kind = audio_formats.identify(data)
    except ValueError as error:
        raise AttachmentError(str(error)) from error
    require_audio(allowed, kind)
    return StagedAttachment(path, audio_formats.MEDIA_TYPES[kind], base64.b64encode(data).decode('ascii'), len(data))


def image_media_type(data: bytes) -> str | None:
    if data.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if data.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if data.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if (len(data) >= 12
            and data.startswith(b"RIFF")
            and data[8:12] == b"WEBP"):
        return "image/webp"
    return None


def image_attachment_from_bytes(path: str, data: bytes, *,
                                max_bytes: int | None = None) -> StagedAttachment:
    """Encode an owned snapshot shared by /image and Read; never reopen its name.

    Signature checks identify supported formats, not whether the complete image
    decodes. Decoding and visual preprocessing remain the provider's job.
    """
    limit = ATTACHMENT_MAX_BYTES if max_bytes is None else max_bytes
    if limit < 1:
        raise ValueError("image attachment limit must be positive")
    if len(data) > limit:
        raise AttachmentError(
            f"image exceeds the {limit}-byte maximum")
    media_type = image_media_type(data)
    if media_type is None:
        raise AttachmentError(
            "unsupported image data; expected PNG, JPEG, GIF, or WebP")
    return StagedAttachment(
        path=path,
        media_type=media_type,
        encoded_data=base64.b64encode(data).decode("ascii"),
        byte_size=len(data),
    )


def parse_command(command: str):
    """After one separator the rest is the filename, including whitespace."""
    text = command.lstrip()
    for name in ['image', 'audio']:
        prefix = '/' + name
        if text.startswith(prefix):
            rest = text[len(prefix):]
            if not rest or rest[0].isspace():
                return name, rest[1:]
    return None


def load_attachment(path_text: str, kind='image', *, base_dir=None, max_bytes=None,
                    allowed_audio=frozenset()) -> StagedAttachment:
    """Snapshot a regular file once, before the next prompt can change cwd."""
    if kind == 'audio':
        require_audio(allowed_audio)
    elif kind != 'image':
        raise AttachmentError('expected an image or audio recording')
    if not path_text:
        raise AttachmentError("path is required")
    limit = ATTACHMENT_MAX_BYTES if max_bytes is None else max_bytes
    if limit < 1:
        raise ValueError("attachment limit must be positive")

    path = path_text
    directory = None
    if not os.path.isabs(path):
        if base_dir is None:
            raise AttachmentError("a relative path needs a working directory")
        if kind == 'audio':
            if os.open not in os.supports_dir_fd:
                raise AttachmentError('Use an absolute audio path on this platform.')
            directory = base_dir
        else:
            path = os.path.join(base_dir, path)

    flags = os.O_RDONLY
    flags |= getattr(os, "O_CLOEXEC", 0)
    flags |= getattr(os, "O_NONBLOCK", 0)
    fd = None
    try:
        if directory is None:
            fd = os.open(path, flags)
        else:
            parent = os.open(directory, getattr(os, 'O_PATH', os.O_RDONLY) | os.O_DIRECTORY)
            try:
                fd = os.open(path, flags, dir_fd=parent)
            finally:
                os.close(parent)
        file_stat = os.fstat(fd)
        if not stat.S_ISREG(file_stat.st_mode):
            raise AttachmentError(f"not a regular file: {path}")
        if file_stat.st_size > limit:
            raise AttachmentError(f"{kind} is {file_stat.st_size} bytes; maximum is {limit} bytes")
        with os.fdopen(fd, "rb") as source:
            fd = None
            data = source.read(limit + 1)
    except AttachmentError:
        raise
    except (OSError, ValueError) as error:
        detail = getattr(error, "strerror", None) or str(error)
        raise AttachmentError(f"cannot read {path}: {detail}") from error
    finally:
        if fd is not None:
            os.close(fd)

    if kind == 'audio':
        return audio_attachment_from_bytes(path, data, allowed_audio, max_bytes=limit)
    return image_attachment_from_bytes(path, data, max_bytes=limit)
