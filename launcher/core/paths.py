"""
统一路径管理 - 兼容源码运行和 PyInstaller 打包后运行，以及 U 盘换盘符场景。

规则：
  - 打包 exe：BASE_DIR = exe 所在目录（sys.executable 的父目录）
  - 源码运行：BASE_DIR = launcher/ 的上两级目录（项目根目录）
  - 所有路径都基于 BASE_DIR 动态拼接，不存储绝对路径到配置文件

Python / Git 解析（修复）：
  - 原实现把解释器写死为 system/python、system/git，一旦整合包缺失该目录，
    所有检测（Python/CUDA/显存）直接失败。
  - 现在按优先级自动回退：system 便携版 -> webui/venv 虚拟环境 -> 系统 PATH / 常见安装目录。
"""
import os
import sys
import shutil


def get_base_dir() -> str:
    if getattr(sys, "frozen", False):
        # PyInstaller 打包后
        # sys.argv[0] 可能是 "G:path\to\exe.exe"（缺反斜杠），需要修正
        raw = sys.argv[0]
        # 修正 Windows 盘符后缺反斜杠：G:foo -> G:\foo
        if len(raw) >= 2 and raw[1] == ":" and (len(raw) == 2 or raw[2] not in ("/", "\\")):
            raw = raw[:2] + "\\" + raw[2:]
        exe_path = os.path.abspath(raw)
        return os.path.dirname(exe_path)
    else:
        return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


BASE_DIR   = get_base_dir()
WEBUI_DIR  = os.path.join(BASE_DIR, "webui")
EXT_DIR    = os.path.join(BASE_DIR, "webui", "extensions")
ENV_BAT    = os.path.join(BASE_DIR, "system", "environment.bat")
COMFY_YAML = os.path.join(BASE_DIR, "comfy_paths.yaml")
CONFIG_FILE = os.path.join(BASE_DIR, "launcher_config.json")


def _first_existing(candidates: list[str]) -> str:
    """返回第一个真实存在的文件路径；都不存在时返回第一个候选（便于报错定位）。"""
    for p in candidates:
        if p and os.path.isfile(p):
            return p
    return candidates[0] if candidates else ""


def find_python_exe() -> str:
    """
    解析可用的 Python 解释器，优先级：
      1. system/python/python.exe         整合包自带的便携版 Python
      2. webui/venv/Scripts/python.exe    项目虚拟环境（已安装 torch 等依赖）
      3. 系统 PATH 上的 python.exe / python3 / py
    """
    candidates = [
        os.path.join(BASE_DIR, "system", "python", "python.exe"),
        os.path.join(WEBUI_DIR, "venv", "Scripts", "python.exe"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    for name in ("python", "python3", "py"):
        w = shutil.which(name)
        if w:
            return w
    return candidates[0]


def find_git_exe() -> str:
    """
    解析可用的 Git，优先级：
      1. system/git/bin/git.exe          整合包自带的便携版 Git
      2. C:/Program Files/Git/cmd/git.exe    Git for Windows 标准安装
      3. 系统 PATH 上的 git
    """
    program_files = os.environ.get("ProgramFiles", r"C:\Program Files")
    program_files_x86 = os.environ.get("ProgramFiles(x86)", r"C:\Program Files (x86)")
    candidates = [
        os.path.join(BASE_DIR, "system", "git", "bin", "git.exe"),
        os.path.join(program_files, "Git", "cmd", "git.exe"),
        os.path.join(program_files, "Git", "bin", "git.exe"),
        os.path.join(program_files_x86, "Git", "cmd", "git.exe"),
    ]
    for p in candidates:
        if os.path.isfile(p):
            return p
    w = shutil.which("git")
    if w:
        return w
    return candidates[0]


# 兼容旧代码：模块级常量，导入时自动解析出可用的解释器
PYTHON_EXE = find_python_exe()
GIT_EXE    = find_git_exe()


def get_python_exe() -> str:
    """获取 Python 解释器路径（每次调用重新解析，可感知运行中新安装的 Python）"""
    return find_python_exe()


def get_git_exe() -> str:
    """获取 Git 路径（每次调用重新解析）"""
    return find_git_exe()


def get_webui_dir() -> str:
    """获取 WebUI 目录"""
    return WEBUI_DIR
