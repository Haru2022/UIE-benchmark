#!/usr/bin/env python3
"""多人标注账号管理工具。"""

import argparse
import getpass
import os
import sys

from auth_store import AccountStore, AdminSecretStore


APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_ACCOUNTS = os.path.join(APP_DIR, "private", "accounts.json")
ACCOUNTS_PATH = os.environ.get("ANNOTATION_ACCOUNTS_PATH", DEFAULT_ACCOUNTS)
DEFAULT_ADMIN_SECRET = os.path.join(APP_DIR, "private", "admin_secret.json")
ADMIN_SECRET_PATH = os.environ.get(
    "ANNOTATION_ADMIN_SECRET_PATH", DEFAULT_ADMIN_SECRET)


def prompt_new_password(prompt="请输入密码（至少 8 个字符）: "):
    password = getpass.getpass(prompt)
    confirm = getpass.getpass("请再次输入密码: ")
    if password != confirm:
        raise ValueError("两次输入的密码不一致")
    return password


def require_admin(admin_store):
    if not admin_store.is_initialized():
        raise ValueError(
            "管理员验证密码尚未初始化，请先运行 --init-admin")
    password = getpass.getpass("请输入账户管理验证密码: ")
    if not admin_store.verify(password):
        raise ValueError("账户管理验证密码错误")


def add_user(store, username):
    password = prompt_new_password()
    store.set_password(username, password)
    print(f"账号 {username!r} 已创建或更新。")


def main():
    parser = argparse.ArgumentParser(description="管理多人标注账号")
    sub = parser.add_subparsers(dest="command", required=True)
    add = sub.add_parser("add", help="添加账号或修改密码")
    add.add_argument("username")
    remove = sub.add_parser("remove", help="删除账号")
    remove.add_argument("username")
    sub.add_parser("list", help="列出账号（不显示密码哈希）")
    sub.add_parser("has-users", help=argparse.SUPPRESS)
    sub.add_parser("init-admin", help="首次设置账户管理验证密码")
    sub.add_parser("change-admin", help="修改账户管理验证密码")
    sub.add_parser("has-admin", help=argparse.SUPPRESS)
    args = parser.parse_args()
    store = AccountStore(ACCOUNTS_PATH)
    admin_store = AdminSecretStore(ADMIN_SECRET_PATH)

    try:
        if args.command == "add":
            require_admin(admin_store)
            add_user(store, args.username)
        elif args.command == "remove":
            require_admin(admin_store)
            if not store.remove(args.username):
                print(f"账号不存在: {args.username}", file=sys.stderr)
                return 1
            print(f"账号 {args.username!r} 已删除。")
        elif args.command == "list":
            users = store.usernames()
            print("\n".join(users) if users else "（尚未创建账号）")
        elif args.command == "has-users":
            return 0 if store.has_users() else 1
        elif args.command == "init-admin":
            if admin_store.is_initialized():
                raise ValueError(
                    "管理员验证密码已经初始化；如需修改请使用 --change-admin-password")
            password = prompt_new_password("请设置账户管理验证密码（至少 8 个字符）: ")
            admin_store.initialize(password)
            print("账户管理验证密码已初始化（仅保存 scrypt 哈希）。")
        elif args.command == "change-admin":
            current = getpass.getpass("请输入当前账户管理验证密码: ")
            new_password = prompt_new_password(
                "请输入新的账户管理验证密码（至少 8 个字符）: ")
            admin_store.change(current, new_password)
            print("账户管理验证密码已更新（仅保存 scrypt 哈希）。")
        elif args.command == "has-admin":
            return 0 if admin_store.is_initialized() else 1
    except (OSError, ValueError) as exc:
        print(f"[错误] {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
