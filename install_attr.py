#!/usr/bin/env python3
"""attrkit-train 一键安装：把「检测 + 逐实例属性」能力装进 ultralytics==8.4.225。

流程：定位包 -> 版本门禁 -> 已安装检测 -> sha256 预检 -> 备份 .bak ->
锚点补丁(anchors.json) -> overlay 整文件覆盖(val.py) -> 拷入模块/yaml -> 冒烟自检；
任一步失败自动回滚（恢复 .bak + 删除拷入文件）。

用法：
    python install_attr.py [--ultralytics-path <目录>] [--skip-smoke] [--uninstall]
说明：
    - 只支持 ultralytics==8.4.225（锚点/overlay 按该版本制作，见 overlays/manifest.json）
    - --force 已停用：已安装环境请先 --uninstall（防止用旧 .bak 覆盖原始备份）
    - pip uninstall 不会带走遗留 .bak，--uninstall 会清理
    - 建议 venv/conda 内使用；定位到只读 site-packages 时请显式 --ultralytics-path
"""
from __future__ import annotations

import argparse
import hashlib
import os
import json
import shutil
import subprocess
import sys
from pathlib import Path

SUPPORTED_VERSION = "8.4.225"
REPO = Path(__file__).resolve().parent

# 拷入文件：(仓内相对路径, 包内相对路径)
COPIED = [
    ("head_attr.py", "nn/modules/head_attr.py"),
    ("head_attr_seg.py", "nn/modules/head_attr_seg.py"),
    ("loss_attr.py", "utils/loss_attr.py"),
    ("cfg/models/26/yolo26-attr-n.yaml", "cfg/models/26/yolo26-attr-n.yaml"),
    ("cfg/models/26/yolo26-attr-seg-n.yaml", "cfg/models/26/yolo26-attr-seg-n.yaml"),
]


class InstallerError(RuntimeError):
    """安装器错误；消息面向用户，可直接打印。code 用于差异化退出码。"""

    def __init__(self, msg, code=2):
        super().__init__(msg)
        self.code = code


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    h.update(path.read_bytes())
    return h.hexdigest()


def find_pkg(explicit: str | None = None) -> Path:
    if explicit:
        return Path(explicit).resolve()
    import importlib.util

    spec = importlib.util.find_spec("ultralytics")
    if spec and spec.origin:
        return Path(spec.origin).resolve().parent
    raise InstallerError(
        "ultralytics not found in current python; activate the target venv/conda "
        "or pass --ultralytics-path <package dir>"
    )


def _load_anchors(repo: Path) -> list[dict]:
    anchors = json.loads((repo / "overlays" / "anchors.json").read_text(encoding="utf-8"))
    seg_file = repo / "overlays" / "anchors_seg.json"
    if seg_file.exists():
        # seg 锚点在检测锚点之后顺序应用；其 search 面向检测锚点替换后的文本
        anchors += json.loads(seg_file.read_text(encoding="utf-8"))
    return anchors


def _load_manifest(repo: Path) -> dict:
    return json.loads((repo / "overlays" / "manifest.json").read_text(encoding="utf-8"))


def _patched_files(repo: Path) -> set[str]:
    files = set(_load_manifest(repo))
    files.update(a["file"] for a in _load_anchors(repo))
    return files


def default_smoke(pkg: Path) -> None:
    """冒烟自检：子进程构建 attr 检测/分割模型 + 假前向 + 断言头类型。"""
    cases = [
        (pkg / "cfg" / "models" / "26" / "yolo26-attr-n.yaml", "DetectWithAttributes"),
        (pkg / "cfg" / "models" / "26" / "yolo26-attr-seg-n.yaml", "SegmentWithAttributes"),
    ]
    for yaml, head_name in cases:
        if not yaml.exists():
            raise InstallerError(f"smoke target missing: {yaml}")
        code = (
            "import torch\n"
            "from ultralytics import YOLO\n"
            f"m = YOLO(r'{yaml}')\n"
            "m.model.eval()\n"
            "last = m.model.model[-1]\n"
            f"assert type(last).__name__ == '{head_name}', type(last).__name__\n"
            "with torch.no_grad():\n"
            "    m.model(torch.zeros(1, 3, 64, 64))\n"
            f"print('smoke ok: {head_name}')\n"
        )
        subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            timeout=600,
        )


def install(pkg: Path, repo: Path, smoke=None, force: bool = False) -> None:
    smoke = smoke or default_smoke
    pkg = pkg.resolve()
    repo = repo.resolve()

    # 已安装检测：任何 .bak 都说明装过；--force 一律拒绝（防旧 .bak 覆盖原始备份）
    baks = list(pkg.rglob("*.bak"))
    if baks:
        if force:
            raise InstallerError(
                "already installed; --force is disabled to protect original backups, "
                "run uninstall first"
            )
        raise InstallerError("already installed (found .bak files); run uninstall first")

    # 版本门禁（锚点/overlay 按受测版本制作）
    init = (pkg / "__init__.py").read_text(encoding="utf-8")
    if f'__version__ = "{SUPPORTED_VERSION}"' not in init:
        raise InstallerError(
            f"requires ultralytics=={SUPPORTED_VERSION}; "
            "anchors/overlays are version-pinned, see overlays/manifest.json"
        )

    # 可写性预检：只读 site-packages（pipx/系统 python）会在备份半途 PermissionError
    if not os.access(pkg, os.W_OK):
        raise InstallerError(
            f"package dir is not writable: {pkg}\n"
            "use a venv/conda environment, or pass --ultralytics-path to a writable copy"
        )

    # sha256 预检：overlay 目标必须是纯净官方原件（防覆盖用户已改环境）
    manifest = _load_manifest(repo)
    for rel, want in manifest.items():
        target = pkg / rel
        if not target.exists():
            raise InstallerError(f"overlay target missing: {rel}")
        got = sha256_of(target)
        if got != want:
            raise InstallerError(
                f"sha256 mismatch for {rel}: file differs from pristine "
                f"ultralytics=={SUPPORTED_VERSION}; refusing to overwrite user-modified file",
                code=3,
            )

    try:
        # 备份（在 try 内：只读环境等异常会走统一回滚路径）
        for rel in sorted(_patched_files(repo)):
            shutil.copy2(pkg / rel, pkg / f"{rel}.bak")

        # 锚点补丁
        for a in _load_anchors(repo):
            p = pkg / a["file"]
            t = p.read_text(encoding="utf-8")
            if a["replace"] in t:
                continue  # 幂等
            if a["search"] not in t:
                # 走统一回滚路径：由下方 except 包装为 "install failed, rolled back: ..."
                raise ValueError(
                    f"anchor miss in {a['file']}: {a['search'].splitlines()[0][:60]!r}"
                )
            p.write_text(t.replace(a["search"], a["replace"], 1), encoding="utf-8")

        # overlay 整文件覆盖（sha256 已预检）；仅覆盖提供了同名 overlay 文件的条目，
        # 其余 manifest 条目只做预检（它们由锚点补丁覆盖）
        for rel in manifest:
            overlay_file = repo / "overlays" / Path(rel).name
            if overlay_file.exists():
                shutil.copyfile(overlay_file, pkg / rel)

        # 拷入新模块/yaml
        for src_rel, dst_rel in COPIED:
            dst = pkg / dst_rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(repo / src_rel, dst)

        # 冒烟自检
        try:
            smoke(pkg)
        except Exception as e:  # noqa: BLE001 — 统一回滚
            raise InstallerError(f"smoke failed, rolled back: {e}") from e
    except InstallerError:
        _rollback(pkg)
        raise
    except Exception as e:  # noqa: BLE001 — 统一回滚
        _rollback(pkg)
        raise InstallerError(f"install failed, rolled back: {e}") from e


def _rollback(pkg: Path) -> None:
    """恢复全部 .bak 并删除本次拷入的新文件（新文件无 .bak，必须显式删）。"""
    for bak in pkg.rglob("*.bak"):
        target = pkg / str(bak.relative_to(pkg))[: -len(".bak")]
        shutil.copy2(bak, target)
        bak.unlink()
    for _src_rel, dst_rel in COPIED:
        f = pkg / dst_rel
        if f.exists():
            f.unlink()


def uninstall(pkg: Path) -> None:
    baks = list(pkg.rglob("*.bak"))
    if not baks:
        raise InstallerError("no .bak found — nothing to uninstall")
    _rollback(pkg)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ultralytics-path", help="ultralytics 包目录（缺省自动定位）")
    ap.add_argument("--skip-smoke", action="store_true", help="跳过冒烟自检（测试用）")
    ap.add_argument("--uninstall", action="store_true", help="恢复原始文件并移除拷入内容")
    ap.add_argument("--force", action="store_true", help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    try:
        pkg = find_pkg(args.ultralytics_path)
        if args.uninstall:
            uninstall(pkg)
            print("uninstall done: originals restored, copied files removed")
            return 0
        smoke = (lambda p: None) if args.skip_smoke else None
        install(pkg, REPO, smoke=smoke, force=args.force)  # CLI 场景 overlays 在本仓内
        print(
            f"install OK: ultralytics=={SUPPORTED_VERSION} now has DetectWithAttributes; "
            "training yaml: from ultralytics import YOLO; YOLO('cfg/models/26/yolo26-attr-n.yaml')"
        )
        return 0
    except InstallerError as e:
        print(f"[install_attr] {e}", file=sys.stderr)
        return getattr(e, "code", 2)


if __name__ == "__main__":
    raise SystemExit(main())
