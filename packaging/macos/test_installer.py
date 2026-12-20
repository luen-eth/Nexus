"""Test the generated Installer contract on any Python 3 host."""
from pathlib import Path
import plistlib
import tempfile
import unittest
import xml.etree.ElementTree as ET

from installer import generate


class InstallerTest(unittest.TestCase):
    def test_distribution(self):
        for arch in ("arm64", "x86_64"):
            with self.subTest(arch=arch), tempfile.TemporaryDirectory() as tmp:
                stage = Path(tmp)
                generate(stage, "0.3.0-beta.2", arch)
                info = plistlib.loads((stage / "payload/Nexus.app/Contents/Info.plist").read_bytes())
                self.assertTrue(info["NSMicrophoneUsageDescription"])
                component, = plistlib.loads((stage / "components.plist").read_bytes())
                self.assertFalse(component["BundleIsRelocatable"])
                self.assertEqual(component["RootRelativeBundlePath"], "Nexus.app")
                root = ET.parse(stage / "Distribution.xml")
                self.assertEqual(root.find("options").get("hostArchitectures"), arch)
                self.assertEqual(root.find(".//os-version").get("min"), info["LSMinimumSystemVersion"])
                self.assertEqual(root.find("domains").get("enable_localSystem"), "true")
                choice = root.find("choices-outline/line").get("choice")
                ref = root.find(f"choice[@id='{choice}']/pkg-ref").get("id")
                self.assertEqual(ref, "org.luen.nexus.desktop")
                package = root.find(f"pkg-ref[@id='{ref}']")
                self.assertEqual(package.text, "NexusCore.pkg")
                self.assertEqual(package.get("version"), info["CFBundleVersion"])
                for page in ("welcome", "conclusion"):
                    content = stage / "resources" / root.find(page).get("file")
                    self.assertTrue(content.read_text(encoding="utf-8").strip())
                self.assertEqual(root.find("license").get("file"), "License.txt")

    def test_invalid_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            for version, arch in (("bad", "arm64"), ("0.3.0", "universal")):
                with self.assertRaises(ValueError):
                    generate(Path(tmp), version, arch)


if __name__ == "__main__":
    unittest.main()
