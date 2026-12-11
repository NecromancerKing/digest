"""``github_release`` backend: state files as assets of one release in the content repository.

The release (tag ``pipeline-state`` by default) exists only to hold files and is never
marked as the latest release. It is created on first use.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import httpx

from digest.state.base import StateStoreError

log = logging.getLogger(__name__)

# State files are hundreds of MB, so a dropped connection or a GitHub 5xx midway is
# expected now and then (D41). Each call gets this many tries, with these pauses between.
ATTEMPTS = 3
BACKOFF_S = (10.0, 30.0)

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
RELEASE_BODY = (
    "Holds the pipeline's state and snapshot files. Managed by the pipeline; do not edit."
)


class GitHubReleaseBlobs:
    def __init__(
        self,
        repo: str,
        token: str,
        tag: str = "pipeline-state",
        *,
        client: httpx.Client | None = None,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.repo = repo
        self.tag = tag
        self._client = client or httpx.Client(
            timeout=httpx.Timeout(30.0, read=120.0),
            follow_redirects=True,  # httpx drops Authorization on cross-origin redirects
            transport=httpx.HTTPTransport(retries=3),
        )
        self._headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "digest-pipeline",
        }
        self._release_id: int | None = None
        self._assets: dict[str, int] | None = None
        self._sleep = sleep

    # -- HTTP helpers

    def _retrying(
        self,
        op: str,
        call: Callable[[], httpx.Response],
        before_retry: Callable[[], None] | None = None,
    ) -> httpx.Response:
        """Run ``call`` up to ATTEMPTS times while it fails with a network error or a 5xx.

        Returns the last response (the caller checks 4xx and a final 5xx), or raises
        ``StateStoreError`` if the last try was a network error.
        """
        for attempt in range(1, ATTEMPTS + 1):
            if attempt > 1:
                self._sleep(BACKOFF_S[min(attempt - 2, len(BACKOFF_S) - 1)])
                if before_retry is not None:
                    before_retry()
            try:
                resp = call()
            except httpx.HTTPError as e:
                cause = type(e).__name__
                if attempt == ATTEMPTS:
                    raise StateStoreError(f"{op}: {cause}", cause=cause) from e
                log.warning(
                    "state_store_retry",
                    extra={"op": op, "attempt": attempt, "http_status": None, "cause": cause},
                )
                continue
            if resp.status_code < 500 or attempt == ATTEMPTS:
                return resp
            log.warning(
                "state_store_retry",
                extra={"op": op, "attempt": attempt, "http_status": resp.status_code},
            )
        raise AssertionError("unreachable")

    def _request(
        self,
        op: str,
        method: str,
        url: str,
        before_retry: Callable[[], None] | None = None,
        **kwargs: Any,
    ) -> httpx.Response:
        headers = {**self._headers, **kwargs.pop("headers", {})}
        return self._retrying(
            op,
            lambda: self._client.request(method, url, headers=headers, **kwargs),
            before_retry,
        )

    @staticmethod
    def _check(resp: httpx.Response, what: str) -> None:
        if resp.is_error:
            raise StateStoreError(f"{what}: HTTP {resp.status_code}", resp.status_code)

    # -- release and asset index

    def _release(self) -> int:
        if self._release_id is not None:
            return self._release_id
        resp = self._request(
            "get_release", "GET", f"{API}/repos/{self.repo}/releases/tags/{self.tag}"
        )
        if resp.status_code == 404:
            resp = self._request(
                "create_release",
                "POST",
                f"{API}/repos/{self.repo}/releases",
                json={
                    "tag_name": self.tag,
                    "name": self.tag,
                    "body": RELEASE_BODY,
                    "draft": False,
                    "prerelease": False,
                    "make_latest": "false",
                },
            )
            self._check(resp, f"create release {self.tag}")
        else:
            self._check(resp, f"get release {self.tag}")
        self._release_id = int(cast(dict[str, Any], resp.json())["id"])
        return self._release_id

    def _index(self, refresh: bool = False) -> dict[str, int]:
        if self._assets is not None and not refresh:
            return self._assets
        release = self._release()
        assets: dict[str, int] = {}
        page = 1
        while True:
            resp = self._request(
                "list",
                "GET",
                f"{API}/repos/{self.repo}/releases/{release}/assets",
                params={"per_page": 100, "page": page},
            )
            self._check(resp, "list assets")
            batch = cast(list[dict[str, Any]], resp.json())
            for a in batch:
                if a.get("state", "uploaded") == "uploaded":
                    assets[str(a["name"])] = int(a["id"])
            if len(batch) < 100:
                break
            page += 1
        self._assets = assets
        return assets

    # -- Blobs

    def list(self) -> list[str]:
        return sorted(self._index(refresh=True))

    def get(self, name: str, dest: Path) -> None:
        asset_id = self._index().get(name)
        if asset_id is None:
            raise StateStoreError(f"no such asset {name!r}")
        url = f"{API}/repos/{self.repo}/releases/assets/{asset_id}"
        headers = {**self._headers, "Accept": "application/octet-stream"}

        def download() -> httpx.Response:
            with self._client.stream("GET", url, headers=headers) as resp:
                if resp.status_code < 500:
                    self._check(resp, f"download {name}")
                    with dest.open("wb") as f:
                        for chunk in resp.iter_bytes():
                            f.write(chunk)
                return resp

        self._check(self._retrying("download", download), f"download {name}")

    def put(self, src: Path, name: str) -> None:
        release = self._release()
        resp = self._request(
            "upload",
            "POST",
            f"{UPLOADS}/repos/{self.repo}/releases/{release}/assets",
            before_retry=lambda: self._remove_leftover(name),
            params={"name": name},
            headers={"Content-Type": "application/gzip"},
            content=src.read_bytes(),
        )
        self._check(resp, f"upload {name}")
        self._index()[name] = int(cast(dict[str, Any], resp.json())["id"])

    def _remove_leftover(self, name: str) -> None:
        """Delete what a broken upload may have left under ``name``, so a retry is not a 422.

        GitHub can keep a half-uploaded asset (state "starter") that blocks the name.
        """
        release = self._release()
        page = 1
        while True:
            resp = self._request(
                "list",
                "GET",
                f"{API}/repos/{self.repo}/releases/{release}/assets",
                params={"per_page": 100, "page": page},
            )
            self._check(resp, "list assets")
            batch = cast(list[dict[str, Any]], resp.json())
            for a in batch:
                if a["name"] == name:
                    resp = self._request(
                        "delete", "DELETE", f"{API}/repos/{self.repo}/releases/assets/{a['id']}"
                    )
                    if resp.status_code != 404:
                        self._check(resp, f"delete leftover {name}")
                    return
            if len(batch) < 100:
                return
            page += 1

    def delete(self, name: str) -> None:
        asset_id = self._index().get(name)
        if asset_id is None:
            return
        resp = self._request(
            "delete", "DELETE", f"{API}/repos/{self.repo}/releases/assets/{asset_id}"
        )
        if resp.status_code != 404:
            self._check(resp, f"delete {name}")
        self._index().pop(name, None)

    def delete_release(self) -> None:
        """Remove the release and its tag. Used by the integration test's cleanup only."""
        release = self._release()
        self._check(
            self._request(
                "delete_release", "DELETE", f"{API}/repos/{self.repo}/releases/{release}"
            ),
            "delete release",
        )
        resp = self._request(
            "delete_tag", "DELETE", f"{API}/repos/{self.repo}/git/refs/tags/{self.tag}"
        )
        if resp.status_code not in (204, 404, 422):
            self._check(resp, "delete tag")
        self._release_id = None
        self._assets = None
