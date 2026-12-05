"""install_attr.py 单元测试：全部使用合成包树/合成仓，不依赖真实 ultralytics。"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

import install_attr as inst  # noqa: E402

ANCHORS = [
    {
        "file": "nn/tasks.py",
        "search": "from ultralytics.nn.modules import (\n    Detect,\n    Segment,\n)",
        "replace": "from ultralytics.nn.modules import (\n    Detect,\n    DetectWithAttributes,\n    Segment,\n)",
    },
]
ANCHOR_MISS = [
    {
        "file": "nn/tasks.py",
        "search": "THIS LINE DOES NOT EXIST ANYWHERE\n",
        "replace": "nope\n",
    },
]


def make_fake_pkg(root: Path, version: str = "8.4.225") -> Path:
    pkg = root / "ultralytics"
    (pkg / "nn" / "modules").mkdir(parents=True)
    (pkg / "cfg" / "models" / "26").mkdir(parents=True)
    (pkg / "models" / "yolo" / "detect").mkdir(parents=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{version}"\n', encoding="utf-8")
    (pkg / "nn" / "tasks.py").write_text(
        "from ultralytics.nn.modules import (\n    Detect,\n    Segment,\n)\n\n"
        "def parse_model(m):\n    return 'detect'\n",
        encoding="utf-8",
    )
    (pkg / "nn" / "modules" / "__init__.py").write_text(
        "from .head import Detect\n__all__ = ['Detect']\n", encoding="utf-8"
    )
    (pkg / "cfg" / "default.yaml").write_text("cls: 0.5\n", encoding="utf-8")
    (pkg / "models" / "yolo" / "detect" / "val.py").write_text(
        "# pure 225 val.py\nprint('pure')\n", encoding="utf-8"
    )
    return pkg


def make_fake_repo(tmp_path: Path, pkg: Path, anchors=ANCHORS) -> Path:
    repo = tmp_path / "attrkit-train"
    (repo / "overlays").mkdir(parents=True)
    (repo / "cfg" / "models" / "26").mkdir(parents=True)
    (repo / "head_attr.py").write_text("# attr head module\n", encoding="utf-8")
    (repo / "loss_attr.py").write_text("# attr loss module\n", encoding="utf-8")
    (repo / "cfg/models/26/yolo26-attr-n.yaml").write_text("scale: n\n", encoding="utf-8")
    (repo / "overlays/val.py").write_text("# overlay val for 225\nHAS_ATTR = True\n", encoding="utf-8")
    (repo / "overlays/anchors.json").write_text(json.dumps(anchors), encoding="utf-8")
    val = pkg / "models/yolo/detect/val.py"
    manifest = {"models/yolo/detect/val.py": hashlib.sha256(val.read_bytes()).hexdigest()}
    (repo / "overlays/manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    return repo


def copied_files(pkg: Path):
    return [
        pkg / "nn/modules/head_attr.py",
        pkg / "utils/loss_attr.py",
        pkg / "cfg/models/26/yolo26-attr-n.yaml",
    ]


def test_version_gate_rejects(tmp_path):
    pkg = make_fake_pkg(tmp_path, version="8.4.224")
    repo = make_fake_repo(tmp_path, pkg)
    with pytest.raises(inst.InstallerError, match="8.4.225"):
        inst.install(pkg, repo, smoke=lambda p: None)


def test_anchor_patch_and_already_installed(tmp_path):
    pkg = make_fake_pkg(tmp_path)
    repo = make_fake_repo(tmp_path, pkg)
    inst.install(pkg, repo, smoke=lambda p: None)
    tasks = (pkg / "nn/tasks.py").read_text(encoding="utf-8")
    assert "DetectWithAttributes" in tasks
    assert (pkg / "nn/modules/head_attr.py").exists()
    # 幂等：重复安装拒绝（已安装过）
    with pytest.raises(inst.InstallerError, match="already installed"):
        inst.install(pkg, repo, smoke=lambda p: None)


def test_overlay_sha_mismatch_rejected(tmp_path):
    pkg = make_fake_pkg(tmp_path)
    repo = make_fake_repo(tmp_path, pkg)
    val = pkg / "models/yolo/detect/val.py"
    val.write_text("# user modified val.py\n", encoding="utf-8")  # 破坏 sha
    with pytest.raises(inst.InstallerError, match="sha256"):
        inst.install(pkg, repo, smoke=lambda p: None)


def test_rollback_removes_copied_files(tmp_path):
    pkg = make_fake_pkg(tmp_path)
    repo = make_fake_repo(tmp_path, pkg)
    original = (pkg / "nn/tasks.py").read_text(encoding="utf-8")

    def boom(p):
        raise RuntimeError("smoke fail")

    with pytest.raises(inst.InstallerError, match="rolled back"):
        inst.install(pkg, repo, smoke=boom)
    assert (pkg / "nn/tasks.py").read_text(encoding="utf-8") == original
    for f in copied_files(pkg):
        assert not f.exists(), f
    # 不残留 .bak
    assert not list(pkg.rglob("*.bak"))


def test_anchor_miss_rolls_back(tmp_path):
    pkg = make_fake_pkg(tmp_path)
    repo = make_fake_repo(tmp_path, pkg, anchors=ANCHOR_MISS)
    original = (pkg / "nn/tasks.py").read_text(encoding="utf-8")
    with pytest.raises(inst.InstallerError, match="rolled back"):
        inst.install(pkg, repo, smoke=lambda p: None)
    assert (pkg / "nn/tasks.py").read_text(encoding="utf-8") == original
    for f in copied_files(pkg):
        assert not f.exists()


def test_uninstall_restores(tmp_path):
    pkg = make_fake_pkg(tmp_path)
    repo = make_fake_repo(tmp_path, pkg)
    original_tasks = (pkg / "nn/tasks.py").read_text(encoding="utf-8")
    original_val = (pkg / "models/yolo/detect/val.py").read_text(encoding="utf-8")
    inst.install(pkg, repo, smoke=lambda p: None)
    inst.uninstall(pkg)
    assert (pkg / "nn/tasks.py").read_text(encoding="utf-8") == original_tasks
    assert (pkg / "models/yolo/detect/val.py").read_text(encoding="utf-8") == original_val
    for f in copied_files(pkg):
        assert not f.exists()
    assert not list(pkg.rglob("*.bak"))


def test_force_refuses(tmp_path):
    pkg = make_fake_pkg(tmp_path)
    repo = make_fake_repo(tmp_path, pkg)
    (pkg / "nn/tasks.py.bak").write_text("stale bak\n", encoding="utf-8")  # 模拟已安装
    with pytest.raises(inst.InstallerError, match="uninstall"):
        inst.install(pkg, repo, smoke=lambda p: None, force=True)
