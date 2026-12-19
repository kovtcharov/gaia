# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""Run the rendered Agent UI voice test against a real gaiacpp and a scripted model.

Build gaiacpp, install the webui test dependencies and set GAIA_TEST_GAIACPP.
Run from the checkout with pytest tests/integration/harness_contract/voice_ui.py.
"""

import os
import subprocess
from pathlib import Path

from .surfaces import ui_session
from .world import REPO, SAVED_MODEL, World, gaiacpp_binary


def test_rendered_agent_ui(tmp_path: Path):
    if not gaiacpp_binary():
        raise RuntimeError("Set GAIA_TEST_GAIACPP to the built gaiacpp.")
    web = REPO / "src/gaia/apps/webui"
    world = World(tmp_path, source_agent=False)
    try:
        world.configure(default_model=SAVED_MODEL, flagship_agent="gaiacpp")
        world.mark_agent_installed()
        world.start_model_server()
        world.play(
            [
                {
                    "when": "[Voice turn:",
                    "then": "<spoken>Blue sky.</spoken> Additional detail.",
                }
            ]
        )
        world.start_backend()
        subprocess.run(
            [
                "node",
                "node_modules/vitest/vitest.mjs",
                "run",
                "src/voice/__tests__/controller.test.ts",
                "-t",
                "rendered Agent UI",
            ],
            check=True,
            cwd=web,
            env=dict(
                os.environ,
                GAIA_TEST_VOICE_UI=world.url,
                GAIA_TEST_VOICE_SESSION=ui_session(world),
                GAIA_TEST_VOICE_TOKEN=(world.gaia_home / "agent-ui-token")
                .read_text("utf-8")
                .strip(),
            ),
        )
        if world.agent_program() != "gaiacpp":
            raise RuntimeError("The rendered turn did not use gaiacpp.")
    finally:
        world.stop()
