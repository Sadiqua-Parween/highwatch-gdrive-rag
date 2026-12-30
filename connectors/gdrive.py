"""Google Drive connector supporting Service Account and OAuth 2.0 Desktop auth.

Handles:
- Recursive subfolder traversal (preserving folder_path for Archive/Restricted tagging)
- Excluding trashed items (so deleted Drive files disappear on incremental sync)
- Exporting native Google Docs to text/plain
- Downloading PDFs, DOCX, and TXT files directly
"""

from __future__ import annotations

import io
import os
from typing import Optional

from .base import BaseConnector, FetchedDocument, RemoteFileMeta

SCOPES = ["https://www.googleapis.com/auth/drive.readonly"]
FOLDER_MIME = "application/vnd.google-apps.folder"
GOOGLE_DOC_MIME = "application/vnd.google-apps.document"


def _build_credentials(
    service_account_file: Optional[str] = None,
    oauth_client_file: Optional[str] = None,
    token_file: Optional[str] = None,
):
    if service_account_file and os.path.exists(service_account_file):
        from google.oauth2 import service_account

        return service_account.Credentials.from_service_account_file(
            service_account_file, scopes=SCOPES
        )

    from google.auth.transport.requests import Request
    from google.oauth2.credentials import Credentials
    from google_auth_oauthlib.flow import InstalledAppFlow

    creds = None
    if token_file and os.path.exists(token_file):
        creds = Credentials.from_authorized_user_file(token_file, SCOPES)

    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            creds.refresh(Request())
        else:
            if not oauth_client_file or not os.path.exists(oauth_client_file):
                raise RuntimeError(
                    "Google Drive credentials not found. Provide either "
                    "GDRIVE_SERVICE_ACCOUNT_FILE or GDRIVE_OAUTH_CLIENT_FILE."
                )
            flow = InstalledAppFlow.from_client_secrets_file(oauth_client_file, SCOPES)
            creds = flow.run_local_server(port=0)
        if token_file:
            with open(token_file, "w") as f:
                f.write(creds.to_json())
    return creds


class GoogleDriveConnector(BaseConnector):
    def __init__(
        self,
        folder_id: str,
        service_account_file: Optional[str] = None,
        oauth_client_file: Optional[str] = None,
        token_file: Optional[str] = None,
    ):
        if not folder_id:
            raise ValueError("GDRIVE_FOLDER_ID must be set when SYNC_SOURCE=gdrive")
        self.folder_id = folder_id
        self.service_account_file = service_account_file
        self.oauth_client_file = oauth_client_file
        self.token_file = token_file
        self._service = None

    @property
    def service(self):
        if self._service is None:
            from googleapiclient.discovery import build

            creds = _build_credentials(
                service_account_file=self.service_account_file,
                oauth_client_file=self.oauth_client_file,
                token_file=self.token_file,
            )
            self._service = build("drive", "v3", credentials=creds, cache_discovery=False)
        return self._service

    def list_files(self) -> list[RemoteFileMeta]:
        results: list[RemoteFileMeta] = []
        self._walk_folder(self.folder_id, "", results)
        return results

    def _walk_folder(self, folder_id: str, prefix: str, out: list[RemoteFileMeta]) -> None:
        page_token = None
        query = f"'{folder_id}' in parents and trashed = false"
        fields = "nextPageToken, files(id, name, mimeType, modifiedTime, md5Checksum, size)"

        while True:
            resp = (
                self.service.files()
                .list(
                    q=query,
                    fields=fields,
                    pageSize=100,
                    pageToken=page_token,
                    supportsAllDrives=True,
                    includeItemsFromAllDrives=True,
                )
                .execute()
            )
            for item in resp.get("files", []):
                mime = item.get("mimeType", "")
                name = item.get("name", "")
                if mime == FOLDER_MIME:
                    sub = f"{prefix}/{name}" if prefix else name
                    self._walk_folder(item["id"], sub, out)
                    continue
                out.append(
                    RemoteFileMeta(
                        doc_id=item["id"],
                        file_name=name,
                        mime_type=mime,
                        modified_time=item.get("modifiedTime", ""),
                        folder_path=prefix,
                        md5_checksum=item.get("md5Checksum", ""),
                        source="gdrive",
                        size_bytes=int(item.get("size", 0) or 0),
                    )
                )
            page_token = resp.get("nextPageToken")
            if not page_token:
                break

    def fetch_file(self, meta: RemoteFileMeta) -> FetchedDocument:
        from googleapiclient.http import MediaIoBaseDownload

        buf = io.BytesIO()
        if meta.mime_type == GOOGLE_DOC_MIME:
            request = self.service.files().export_media(
                fileId=meta.doc_id, mimeType="text/plain"
            )
            exported_mime = "text/plain"
        else:
            request = self.service.files().get_media(fileId=meta.doc_id)
            exported_mime = meta.mime_type

        downloader = MediaIoBaseDownload(buf, request)
        done = False
        while not done:
            _, done = downloader.next_chunk()

        return FetchedDocument(
            meta=meta,
            content=buf.getvalue(),
            exported_mime_type=exported_mime,
        )
