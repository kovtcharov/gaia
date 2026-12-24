// Copyright(C) 2026 Advanced Micro Devices, Inc. All rights reserved.
// SPDX-License-Identifier: MIT

import { samePath, type LiveDocument } from '../../stores/artifactStore';
import { selectSessionPermissionPrompt, useNotificationStore } from '../../stores/notificationStore';
import { askedFiles, WRITE_FILES_TOOL } from '../../utils/permissionFiles.core';

/** A draft can stream before the write is approved. Keep it read-only until the tool reports its result. */
export function useDraftApproval(chat: string, draft: LiveDocument | undefined): boolean {
    const prompt = useNotificationStore(selectSessionPermissionPrompt(chat));
    if (draft?.status !== 'writing' || !prompt) return false;
    if (prompt.tool === WRITE_FILES_TOOL) {
        return askedFiles(prompt)?.files.some((file) => samePath(file.path, draft.path)) ?? false;
    }
    if (prompt.tool !== 'write_file' && prompt.tool !== 'file_write') return false;
    const target = prompt.toolArgs?.file_path ?? prompt.toolArgs?.path;
    return typeof target === 'string' && samePath(target, draft.path);
}
