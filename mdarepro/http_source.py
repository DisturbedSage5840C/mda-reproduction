"""Read byte ranges of a remote file: small slices, or a resumable stream."""

from collections.abc import Iterator
from urllib.request import Request, urlopen

from mdarepro.pile_index import ByteSource

PARTIAL_CONTENT = 206
TIMEOUT_SECONDS = 60
STREAM_CHUNK = 1024 * 1024


def http_source(url: str) -> ByteSource:
    def read(offset: int, length: int) -> bytes:
        request = Request(url, headers={"Range": f"bytes={offset}-{offset + length - 1}"})
        with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
            # A 200 means the whole file is coming: refuse before reading any of it.
            if response.status != PARTIAL_CONTENT:
                raise OSError(f"server ignored the byte range "
                              f"(status {response.status}): {url}")
            return response.read()

    return read


def http_stream(url: str, offset: int) -> Iterator[bytes]:
    """Yield the file from byte `offset` to its end, a chunk at a time."""
    request = Request(url, headers={"Range": f"bytes={offset}-"})
    with urlopen(request, timeout=TIMEOUT_SECONDS) as response:
        if response.status != PARTIAL_CONTENT:
            raise OSError(f"server ignored the byte range "
                          f"(status {response.status}): {url}")
        while chunk := response.read(STREAM_CHUNK):
            yield chunk
