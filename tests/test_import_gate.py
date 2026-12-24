import asyncio
import json
import zipfile
from pathlib import Path

from src.codegen import import_gate as ig
from src.codegen.syntax_gate import STATUS_FIXED, STATUS_NEEDS_REPAIR, validate_files


async def _no_babel_errors(paths, cwd=None):
    return {p: [] for p in paths}


HEADER = (
    'import { Button } from "@chakra-ui/react";\n'
    "const Header = ({ uirId, text }) => (\n"
    "  <header data-uir-id={uirId}><Button colorScheme=\"blue\">{text}</Button></header>\n"
    ");\n"
    "export default Header;\n"
)


def test_allowed_packages_come_from_the_template():
    allowed = ig.allowed_packages()
    for name in ("react", "react-dom", "lucide-react", "clsx", "framer-motion"):
        assert name in allowed


def test_installed_and_relative_imports_pass():
    src = (
        'import React, { useState } from "react";\n'
        'import { Menu } from "lucide-react";\n'
        'import clsx from "clsx";\n'
        'import Footer from "./Footer";\n'
        'import "../index.css";\n'
    )
    files = {"src/components/Header.jsx": src, "src/components/Footer.jsx": "export default () => null"}
    assert ig.check_imports("src/components/Header.jsx", src, files) == []


def test_chakra_is_flagged_and_shimmable():
    errors = ig.check_imports("src/components/Header.jsx", HEADER, {"src/components/Header.jsx": HEADER})
    assert [e["code"] for e in errors] == [ig.REASON_UNRESOLVED_IMPORT]
    assert errors[0]["shim"] is True and errors[0]["line"] == 1


def test_hook_import_is_not_shimmable():
    src = 'import { useToast } from "@chakra-ui/react";\nexport default () => null;\n'
    (err,) = ig.check_imports("src/App.jsx", src, {"src/App.jsx": src})
    assert err["shim"] is False


def test_missing_local_component_is_flagged():
    src = 'import Nav from "./Nav";\nexport default () => <Nav />;\n'
    (err,) = ig.check_imports("src/App.jsx", src, {"src/App.jsx": src})
    assert err["code"] == ig.REASON_UNRESOLVED_LOCAL


def test_shim_replaces_import_and_keeps_alias_local_name():
    src = 'import { Button as Btn, Box } from "@chakra-ui/react";\nexport default () => <Box><Btn>x</Btn></Box>;\n'
    out, replaced = ig.shim_unresolved_imports(src)
    assert replaced == ["@chakra-ui/react"]
    assert "chakra-ui/react\"" not in out.split("\n", 1)[1]
    assert "const Btn = ({ children, ...props }) => <button" in out
    assert "const Box = ({ children, ...props }) => <div" in out
    assert ig.check_imports("src/App.jsx", out, {"src/App.jsx": out}) == []


def test_commented_import_is_ignored():
    src = '// import { Button } from "@chakra-ui/react";\nexport default () => null;\n'
    assert ig.check_imports("src/App.jsx", src, {"src/App.jsx": src}) == []


def test_validate_files_autofixes_unknown_ui_library():
    files = {"src/components/Header.jsx": HEADER}
    outcome = asyncio.run(validate_files(files, validator=_no_babel_errors))
    assert outcome.status == STATUS_FIXED
    fixed = outcome.files["src/components/Header.jsx"]
    assert "@chakra-ui" not in fixed.replace("is not installed", "").split("\n", 1)[1]
    assert outcome.reports["src/components/Header.jsx"].fixed


def test_validate_files_sends_unshimmable_import_to_the_model():
    src = 'import { useToast } from "@chakra-ui/react";\nexport default () => null;\n'
    outcome = asyncio.run(validate_files({"src/App.jsx": src}, validator=_no_babel_errors))
    assert outcome.status == STATUS_NEEDS_REPAIR
    assert "src/App.jsx" in outcome.repairable()


def test_bundle_zip_never_ships_an_undeclared_import(tmp_path):
    from src.demo.app import _build_bundle_zip

    codegen = tmp_path / "codegen"
    (codegen / "src" / "components").mkdir(parents=True)
    (codegen / "src" / "components" / "Header.jsx").write_text(HEADER, encoding="utf-8")
    (codegen / "src" / "App.jsx").write_text(
        'import Header from "./components/Header";\nexport default () => <Header />;\n', encoding="utf-8")
    uir = tmp_path / "ui_tree.json"
    uir.write_text("{}", encoding="utf-8")
    bundle = _build_bundle_zip(tmp_path / "out.zip", uir, codegen)
    with zipfile.ZipFile(bundle) as zf:
        pkg = json.loads(zf.read("package.json"))
        shipped = {n: zf.read(n).decode() for n in zf.namelist() if n.endswith(".jsx")}
    declared = set(pkg["dependencies"]) | {"react", "react-dom"}
    for name, text in shipped.items():
        for ref in ig.parse_imports(text):
            assert ref.is_relative or ref.package in declared, (name, ref.spec)


def test_lucide_named_export_validation_catches_hallucinated_icon():
    bad = 'import { Home, LucideLogo } from "lucide-react";\nexport default () => <Home />;\n'
    errors = ig.check_imports("src/components/Header.jsx", bad, {"src/components/Header.jsx": bad})
    assert len(errors) == 1
    assert errors[0]["code"] == ig.REASON_UNRESOLVED_EXPORT
    assert "LucideLogo" in errors[0]["message"]


def test_bundle_zip_refuses_unresolved_lucide_export(tmp_path):
    import pytest
    from src.demo.app import _build_bundle_zip

    codegen = tmp_path / "codegen"
    (codegen / "src" / "components").mkdir(parents=True)
    (codegen / "src" / "components" / "Header.jsx").write_text(
        'import { LucideLogo } from "lucide-react";\nexport default () => <LucideLogo />;\n',
        encoding="utf-8",
    )
    (codegen / "src" / "App.jsx").write_text(
        'import Header from "./components/Header";\nexport default () => <Header />;\n',
        encoding="utf-8",
    )
    uir = tmp_path / "ui_tree.json"
    uir.write_text("{}", encoding="utf-8")
    with pytest.raises(RuntimeError, match="LucideLogo"):
        _build_bundle_zip(tmp_path / "out.zip", uir, codegen)


def test_dev_dependencies_and_denylist_are_excluded():
    declared = ig.declared_packages()
    allowed = ig.allowed_packages()
    for pkg in ig.RUNTIME_IMPORT_DENYLIST:
        assert pkg not in declared
        assert pkg not in allowed
    src = 'import { defineConfig } from "vite";\nexport default () => null;\n'
    errors = ig.check_imports("src/App.jsx", src, {"src/App.jsx": src})
    assert [e["code"] for e in errors] == [ig.REASON_UNRESOLVED_IMPORT]
