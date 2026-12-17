"""Read small byte ranges of a remote file without downloading the rest."""

from urllib.request import Request, urlopen

from mdarepro.pile_index import ByteSource

PARTIAL_CONTENT = 206
TIMEOUT_SECONDS = 60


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
