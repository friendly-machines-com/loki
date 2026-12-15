"""A short, self-contained mono recording for local attachment tests."""

import io
import wave


def wav_bytes():
    data = io.BytesIO()
    with wave.open(data, 'wb') as stream:
        stream.setnchannels(1)
        stream.setsampwidth(2)
        stream.setframerate(8000)
        stream.writeframes(b'\x08\x10\x01\x80' * 160)
    return data.getvalue()
