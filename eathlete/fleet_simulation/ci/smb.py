"""Transfer simulation artifacts using Samba command-line clients."""

import os
import random
import re
import subprocess
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from eathlete.utils.io_metrics import measure, track_smb


SMB_NOT_FOUND_MARKERS = (
    "NT_STATUS_OBJECT_NAME_NOT_FOUND",
    "NT_STATUS_NO_SUCH_FILE",
    "NT_STATUS_OBJECT_PATH_NOT_FOUND",
)
SMB_LOGON_FAILURE = "session setup failed: NT_STATUS_LOGON_FAILURE"


@dataclass
class SMBConfig:
    """Connection settings and result location for the SMB share."""
    host: str
    share: str
    username: str
    password: str
    domain: str | None
    results_subdir: str


def _smb_error_text(error: subprocess.CalledProcessError) -> str:
    parts = [
        str(error.output or "").strip(),
        str(error.stderr or "").strip(),
    ]
    return "\n".join(part for part in parts if part)


def _is_smb_not_found_error(error: subprocess.CalledProcessError) -> bool:
    return any(marker in _smb_error_text(error) for marker in SMB_NOT_FOUND_MARKERS)


def load_smb_config() -> SMBConfig:
    return SMBConfig(
        host=os.environ["SMB_HOST"],
        share=os.environ["SMB_SHARE"],
        username=os.environ["SMB_USERNAME"],
        password=os.environ["SMB_PASSWORD"],
        domain=os.getenv("SMB_DOMAIN"),
        results_subdir=os.environ["SMB_RESULTS_SUBDIR"],
    )


@contextmanager
def smb_auth_file(config: SMBConfig):
    """Provide a temporary Samba authentication file for a command."""
    fd, auth_path = tempfile.mkstemp(prefix="smb_auth_", text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(f"username = {config.username}\n")
            handle.write(f"password = {config.password}\n")
            if config.domain:
                handle.write(f"domain = {config.domain}\n")
        os.chmod(auth_path, 0o600)
        yield Path(auth_path)
    finally:
        try:
            os.remove(auth_path)
        except FileNotFoundError:
            pass


@track_smb()
def run_smb_command(
    config: SMBConfig, command: str, check: bool = True, *, remote_dir: str | None = None,
) -> subprocess.CompletedProcess:
    with smb_auth_file(config) as auth_file:
        args = ["smbclient", f"//{config.host}/{config.share}", "-A", str(auth_file)]
        if remote_dir is not None:
            args.extend(["-D", remote_dir])
        result = subprocess.run(
            [*args, "-c", command],
            check=False,
            capture_output=True,
            text=True,
        )
        if check and result.returncode != 0:
            raise subprocess.CalledProcessError(
                result.returncode,
                result.args,
                output=result.stdout,
                stderr=result.stderr,
            )
        return result


@track_smb(acl=True)
def run_smb_acl_command(config: SMBConfig, remote_path: str, *args: str) -> subprocess.CompletedProcess:
    remote_path = remote_path.strip("/").replace("\\", "/")
    with smb_auth_file(config) as auth_file:
        return subprocess.run(
            [
                "smbcacls",
                f"//{config.host}/{config.share}",
                remote_path,
                "-A",
                str(auth_file),
                *args,
            ],
            check=False,
            capture_output=True,
            text=True,
        )


def run_smb_command_with_retries(
    config: SMBConfig,
    command: str,
    *,
    remote_dir: str | None = None,
    attempts: int | None = None,
    delay_seconds: float = 5.0,
    max_delay_seconds: float = 60.0,
    logon_only: bool = False,
) -> subprocess.CompletedProcess:
    """Retry a transfer or retry only session setup for directory changes."""
    if attempts is None:
        attempts = 4 if logon_only else 10
    last_error: subprocess.CalledProcessError | None = None
    for attempt in range(1, attempts + 1):
        try:
            return run_smb_command(config, command, check=True, remote_dir=remote_dir)
        except subprocess.CalledProcessError as exc:
            details = _smb_error_text(exc)
            if logon_only:
                # The server has not run the command if session setup failed.
                if SMB_LOGON_FAILURE not in details:
                    raise
            elif _is_smb_not_found_error(exc):
                raise FileNotFoundError(
                    f"SMB path not found while running command: {command}\n{details}"
                ) from exc

            last_error = exc
            if attempt == attempts:
                raise
            retry_delay = min(delay_seconds * 2 ** (attempt - 1), max_delay_seconds)
            if logon_only:
                retry_delay += random.uniform(0, 5)
            print(
                f"SMB command failed (attempt {attempt}/{attempts}), retrying in {retry_delay:.1f}s: "
                f"{exc}\n{details}"
            )
            with measure("smb", "retry_sleep") as metrics:
                metrics["retries"] = 1
                time.sleep(retry_delay)
    assert last_error is not None
    raise last_error


def ensure_remote_dir(config: SMBConfig, remote_dir: str) -> str:
    remote_dir = remote_dir.strip("/").replace("\\", "/")
    parts = [part for part in remote_dir.split("/") if part]
    current_parts: list[str] = []
    for part in parts:
        current_parts.append(part)
        current_dir = "/".join(current_parts)
        parent_dir = "/".join(current_parts[:-1])

        try:
            run_smb_command_with_retries(config, f'cd "{current_dir}"', logon_only=True)
            continue
        except subprocess.CalledProcessError as error:
            if not _is_smb_not_found_error(error):
                error.add_note(f"Could not open SMB directory {current_dir}\n{_smb_error_text(error)}")
                raise

        try:
            run_smb_command_with_retries(
                config, f'mkdir "{part}"', remote_dir=parent_dir or None, logon_only=True,
            )
        except subprocess.CalledProcessError as error:
            # Another job may create a shared parent between the probe and mkdir.
            if "NT_STATUS_OBJECT_NAME_COLLISION" in _smb_error_text(error):
                run_smb_command_with_retries(config, f'cd "{current_dir}"', logon_only=True)
                continue
            error.add_note(f"Could not create SMB directory {current_dir}\n{_smb_error_text(error)}")
            raise

        acl_result = run_smb_acl_command(config, current_dir, "--inherit=allow")
        acl_output = "\n".join(filter(None, (acl_result.stdout, acl_result.stderr))).strip()
        if acl_result.returncode and acl_output != "Already set to inheritable permissions.":
            print(f"Could not enable SMB ACL inheritance on {current_dir} (exit {acl_result.returncode})\n{acl_output}")

    return remote_dir


def download_directory(config: SMBConfig, remote_dir: str, local_dir: Path) -> None:
    local_dir.mkdir(parents=True, exist_ok=True)
    remote_dir = remote_dir.strip("/").replace("\\", "/")
    command = (
        f'cd "{remote_dir}"; '
        f'lcd "{local_dir.as_posix()}"; '
        'prompt OFF; recurse ON; mask ""; mget *'
    )
    run_smb_command_with_retries(config, command)


def download_file(config: SMBConfig, remote_file: str, local_file: Path) -> None:
    """
    Download a file from SMB and create the local parent directory if needed.

    :param config: Connection settings for the source share.
    :param remote_file: Source path relative to the share root.
    :param local_file: Local destination path including the filename.
    """
    local_file.parent.mkdir(parents=True, exist_ok=True)
    remote_parent = str(Path(remote_file).parent).strip("/").replace("\\", "/")
    remote_name = Path(remote_file).name
    command = (
        f'cd "{remote_parent}"; '
        f'lcd "{local_file.parent.as_posix()}"; '
        f'get "{remote_name}" "{local_file.name}"'
    )
    run_smb_command_with_retries(config, command)


def remote_file_exists(config: SMBConfig, remote_file: str) -> bool:
    remote_parent = str(Path(remote_file).parent).strip("/").replace("\\", "/")
    remote_name = Path(remote_file).name
    command = f'cd "{remote_parent}"; allinfo "{remote_name}"'
    return run_smb_command(config, command, check=False).returncode == 0


def delete_remote_file(config: SMBConfig, remote_file: str) -> None:
    parent = Path(remote_file).parent.as_posix().strip("/")
    try:
        run_smb_command_with_retries(config, f'cd "{parent}"; del "{Path(remote_file).name}"')
    except FileNotFoundError:
        pass


def list_remote_directories(config: SMBConfig, remote_dir: str) -> list[str]:
    remote_dir = remote_dir.strip("/").replace("\\", "/")
    result = run_smb_command_with_retries(config, "ls", remote_dir=remote_dir)
    directories = []
    for line in result.stdout.splitlines():
        match = re.match(r"^\s{2}(.+?)\s{2,}D\S*\s+\d+\s+", line)
        if match and match.group(1) not in {".", ".."}:
            directories.append(match.group(1))
    return directories


def clear_remote_dir(config: SMBConfig, remote_dir: str, *, create_if_missing: bool = True) -> None:
    """Clear a directory's contents while keeping the directory itself."""
    remote_dir = remote_dir.replace("\\", "/").strip("/")
    if not remote_dir or {".", ".."}.intersection(remote_dir.split("/")):
        raise ValueError(f"Expected a directory below the SMB share root, got {remote_dir!r}")
    if create_if_missing:
        ensure_remote_dir(config, remote_dir)
    else:
        try:
            run_smb_command_with_retries(config, f'cd "{remote_dir}"', logon_only=True)
        except subprocess.CalledProcessError as error:
            if _is_smb_not_found_error(error):
                return
            error.add_note(f"Could not open SMB directory {remote_dir}\n{_smb_error_text(error)}")
            raise
    _clear_remote_contents(config, remote_dir)


def _clear_remote_contents(config: SMBConfig, remote_dir: str) -> None:
    try:
        run_smb_command_with_retries(config, "del *", remote_dir=remote_dir, logon_only=True)
    except subprocess.CalledProcessError as error:
        details = _smb_error_text(error)
        # A nonrecursive wildcard can have no file matches in an empty or directory-only folder.
        if not re.fullmatch(r"NT_STATUS_(?:NO_SUCH_FILE|OBJECT_NAME_NOT_FOUND) listing [^\n]+", details):
            error.add_note(f"Could not delete files in SMB directory {remote_dir}\n{details}")
            raise

    # smbclient's rmdir does not recursively remove a directory tree.
    # Remove children from the bottom up, including empty scenario folders.
    try:
        children = list_remote_directories(config, remote_dir)
    except subprocess.CalledProcessError as error:
        error.add_note(f"Could not list SMB directory {remote_dir}\n{_smb_error_text(error)}")
        raise
    for name in children:
        child_dir = f"{remote_dir}/{name}"
        _clear_remote_contents(config, child_dir)
        try:
            run_smb_command_with_retries(config, f'rmdir "{name}"', remote_dir=remote_dir, logon_only=True)
        except subprocess.CalledProcessError as error:
            error.add_note(f"Could not remove SMB directory {child_dir}\n{_smb_error_text(error)}")
            raise


def upload_directory(config: SMBConfig, local_dir: Path, remote_dir: str) -> None:
    ensured_remote_dir = ensure_remote_dir(config, remote_dir)
    command = (
        f'cd "{ensured_remote_dir}"; '
        f'lcd "{local_dir.as_posix()}"; '
        'prompt OFF; recurse ON; mask ""; mput *'
    )
    run_smb_command_with_retries(config, command)


def require_local_parquet_files(local_dir: Path) -> None:
    """Require at least one top-level Parquet file before replacing remote files."""
    if not any(path.is_file() for path in local_dir.glob("*.parquet")):
        raise FileNotFoundError(f"No Parquet files to upload in {local_dir}")


def upload_parquet_files(config: SMBConfig, local_dir: Path, remote_dir: str) -> None:
    require_local_parquet_files(local_dir)
    ensured_remote_dir = ensure_remote_dir(config, remote_dir)
    command = (
        f'cd "{ensured_remote_dir}"; '
        f'lcd "{local_dir.as_posix()}"; '
        'prompt OFF; recurse OFF; mask ""; mput *.parquet'
    )
    run_smb_command_with_retries(config, command)


def upload_file(config: SMBConfig, local_file: Path, remote_file: str) -> None:
    """
    Upload a file to SMB and create the remote parent directory if needed.

    :param config: Connection settings for the destination share.
    :param local_file: Local source path.
    :param remote_file: Destination path relative to the share root, including the filename.
    """
    remote_parent = str(Path(remote_file).parent).replace("\\", "/")
    remote_name = Path(remote_file).name
    ensured_remote_parent = ensure_remote_dir(config, remote_parent)
    command = (
        f'cd "{ensured_remote_parent}"; '
        f'lcd "{local_file.parent.as_posix()}"; '
        f'put "{local_file.name}" "{remote_name}"'
    )
    run_smb_command_with_retries(config, command)
