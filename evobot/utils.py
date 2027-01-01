"""跨平台原子文件写入、文件锁、唯一替换与时间解析工具。"""

from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator


def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def parse_iso(value: str | None) -> datetime | None:
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt


def atomic_write(path: Path, text: str, *, encoding: str = "utf-8") -> None:
    """原子写入文本文件：同目录临时文件 + os.replace（Windows 下对占用做短重试）。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=f".{path.name}.", suffix=".tmp")
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding=encoding, newline="\n") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
        last_err: Exception | None = None
        for attempt in range(4):
            try:
                os.replace(tmp_path, path)
                last_err = None
                break
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.05 * (attempt + 1))
        if last_err is not None:
            raise last_err
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise


def atomic_json_write(path: Path, data: Any) -> None:
    text = json.dumps(data, ensure_ascii=False, indent=2) + "\n"
    atomic_write(path, text)


@contextmanager
def file_lock(
    lock_path: Path,
    *,
    thread_lock: threading.Lock | None = None,
    timeout: float = 10.0,
    stale_seconds: float = 60.0,
) -> Iterator[None]:
    """跨平台（Windows/POSIX）线程锁 + O_EXCL 锁文件。"""
    lock_path = Path(lock_path)
    lock_path.parent.mkdir(parents=True, exist_ok=True)

    acquired_thread = False
    if thread_lock is not None:
        thread_lock.acquire()
        acquired_thread = True

    fd: int | None = None
    deadline = time.monotonic() + timeout
    try:
        while True:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"{os.getpid()}:{time.time()}\n".encode("ascii"))
                os.close(fd)
                fd = None
                break
            except FileExistsError:
                try:
                    age = time.time() - lock_path.stat().st_mtime
                    if age > stale_seconds:
                        lock_path.unlink(missing_ok=True)
                        continue
                except OSError:
                    pass
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Timed out waiting for lock: {lock_path}")
                time.sleep(0.02)
        yield
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            lock_path.unlink(missing_ok=True)
        except OSError:
            pass
        if acquired_thread and thread_lock is not None:
            thread_lock.release()


def unique_replace(text: str, old_string: str, new_string: str) -> tuple[bool, str, str]:
    """在文本中精确唯一替换 old_string -> new_string。

    返回 ``(ok, result_text, error_message)``。
    """
    if not old_string:
        return False, text, "old_string must be non-empty"
    count = text.count(old_string)
    if count == 0:
        return False, text, "old_string not found in target content"
    if count > 1:
        return False, text, f"old_string matched {count} times; provide more surrounding context to make it unique"
    return True, text.replace(old_string, new_string, 1), ""
