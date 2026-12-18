package com.qpixelai.app;

import android.service.voice.VoiceInteractionService;

/**
 * Registers QAI-P11 / QAI-S25 as a selectable Android Default Digital Assistant
 * in Settings -> Apps -> Default apps -> Digital assistant app (replacing Gemini).
 */
public class QaiVoiceInteractionService extends VoiceInteractionService {
    @Override
    public void onReady() {
        super.onReady();
    }
}
