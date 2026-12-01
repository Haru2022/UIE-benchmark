"""多人标注账号存储：用户名唯一，密码仅保存 scrypt 哈希。"""

import base64
import fcntl
import hashlib
import hmac
import json
import os
import secrets
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone


SCRYPT_N = 2 ** 14
SCRYPT_R = 8
SCRYPT_P = 1
SCRYPT_DKLEN = 32


def validate_username(username):
    username = (username or "").strip()
    if not username or len(username) > 64:
        raise ValueError("用户名不能为空且不能超过 64 个字符")
    if username in {".", ".."} or any(c in username for c in "/\\\0"):
        raise ValueError("用户名不能包含路径分隔符或空字符")
    if any(c.isspace() for c in username):
        raise ValueError("用户名不能包含空白字符")
    return username


def _derive(password, salt, n=SCRYPT_N, r=SCRYPT_R, p=SCRYPT_P,
            dklen=SCRYPT_DKLEN):
    return hashlib.scrypt(password.encode("utf-8"), salt=salt,
                          n=n, r=r, p=p, dklen=dklen)


def _password_matches(record, password):
    try:
        salt = base64.b64decode(record["salt"], validate=True)
        expected = base64.b64decode(record["password_hash"], validate=True)
        actual = _derive(password, salt, n=int(record["n"]),
                         r=int(record["r"]), p=int(record["p"]),
                         dklen=len(expected))
        return hmac.compare_digest(actual, expected)
    except (KeyError, TypeError, ValueError):
        return False


def _new_password_record(password):
    if len(password) < 8:
        raise ValueError("密码至少需要 8 个字符")
    salt = secrets.token_bytes(16)
    digest = _derive(password, salt)
    return {
        "salt": base64.b64encode(salt).decode("ascii"),
        "password_hash": base64.b64encode(digest).decode("ascii"),
        "n": SCRYPT_N,
        "r": SCRYPT_R,
        "p": SCRYPT_P,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


@contextmanager
def _locked(lock_path, exclusive):
    os.makedirs(os.path.dirname(lock_path), mode=0o700, exist_ok=True)
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o600)
    if os.fstat(fd).st_uid == os.geteuid():
        os.fchmod(fd, 0o600)
    with os.fdopen(fd, "r+") as lock_file:
        fcntl.flock(lock_file.fileno(),
                    fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH)
        try:
            yield
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


class AccountStore:
    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.lock_path = self.path + ".lock"

    def _load_unlocked(self):
        if not os.path.exists(self.path):
            return {"version": 1, "users": {}}
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        if data.get("version") != 1 or not isinstance(data.get("users"), dict):
            raise ValueError(f"账号文件格式错误: {self.path}")
        return data

    def _write_unlocked(self, data):
        parent = os.path.dirname(self.path)
        os.makedirs(parent, mode=0o700, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".accounts.", suffix=".tmp",
                                        dir=parent, text=True)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
            os.chmod(self.path, 0o600)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def usernames(self):
        with _locked(self.lock_path, exclusive=False):
            return sorted(self._load_unlocked()["users"])

    def has_users(self):
        return bool(self.usernames())

    def verify(self, username, password):
        try:
            username = validate_username(username)
        except ValueError:
            return False
        with _locked(self.lock_path, exclusive=False):
            record = self._load_unlocked()["users"].get(username)
            return bool(record and _password_matches(record, password or ""))

    def set_password(self, username, password):
        username = validate_username(username)
        if len(password) < 8:
            raise ValueError("密码至少需要 8 个字符")
        with _locked(self.lock_path, exclusive=True):
            data = self._load_unlocked()
            for other_name, record in data["users"].items():
                if other_name != username and _password_matches(record, password):
                    raise ValueError("该密码已被其他账号使用，请为每人设置不同密码")
            data["users"][username] = _new_password_record(password)
            self._write_unlocked(data)

    def remove(self, username):
        username = validate_username(username)
        with _locked(self.lock_path, exclusive=True):
            data = self._load_unlocked()
            if username not in data["users"]:
                return False
            del data["users"][username]
            self._write_unlocked(data)
            return True


class AdminSecretStore:
    """账户管理验证密码存储；仅保存带随机盐的 scrypt 哈希。"""

    def __init__(self, path):
        self.path = os.path.abspath(path)
        self.lock_path = self.path + ".lock"

    def _load_unlocked(self):
        if not os.path.exists(self.path):
            return None
        with open(self.path, encoding="utf-8") as f:
            data = json.load(f)
        if (data.get("version") != 1
                or not isinstance(data.get("admin_secret"), dict)):
            raise ValueError(f"管理员验证文件格式错误: {self.path}")
        return data

    def _write_unlocked(self, data):
        parent = os.path.dirname(self.path)
        os.makedirs(parent, mode=0o700, exist_ok=True)
        fd, tmp_path = tempfile.mkstemp(prefix=".admin-secret.", suffix=".tmp",
                                        dir=parent, text=True)
        try:
            os.chmod(tmp_path, 0o600)
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                json.dump(data, f, ensure_ascii=False, indent=2)
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp_path, self.path)
            os.chmod(self.path, 0o600)
        finally:
            if os.path.exists(tmp_path):
                os.unlink(tmp_path)

    def is_initialized(self):
        with _locked(self.lock_path, exclusive=False):
            return self._load_unlocked() is not None

    def initialize(self, password):
        with _locked(self.lock_path, exclusive=True):
            if self._load_unlocked() is not None:
                raise ValueError("管理员验证密码已经初始化")
            self._write_unlocked({
                "version": 1,
                "admin_secret": _new_password_record(password),
            })

    def verify(self, password):
        with _locked(self.lock_path, exclusive=False):
            data = self._load_unlocked()
            return bool(data and _password_matches(
                data["admin_secret"], password or ""))

    def change(self, current_password, new_password):
        with _locked(self.lock_path, exclusive=True):
            data = self._load_unlocked()
            if data is None:
                raise ValueError("管理员验证密码尚未初始化")
            if not _password_matches(data["admin_secret"], current_password or ""):
                raise ValueError("管理员验证密码错误")
            data["admin_secret"] = _new_password_record(new_password)
            self._write_unlocked(data)
