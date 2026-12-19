# Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
# SPDX-License-Identifier: MIT
"""The per-turn instruction a voice turn adds, so the answer can be spoken."""

from importlib.resources import files

REPLY_STYLES = ("text", "voice")

# Sent with the user's message, not in the system prompt, so the cached prompt
# prefix for text turns is unchanged.
# The desktop C++ sidecar embeds the same instructions. Only the Python
# agent has the tool for changing settings by voice.
VOICE_TURN_NOTE = " ".join(
    files("gaia.voice").joinpath("turn_note.txt").read_text(encoding="utf-8").splitlines()
).replace(
    "After </spoken>",
    "To change your own voice, speed, volume, captions, chime or wake word, call "
    "set_voice_setting; other settings are the user's to change in Settings. "
    "After </spoken>",
)
