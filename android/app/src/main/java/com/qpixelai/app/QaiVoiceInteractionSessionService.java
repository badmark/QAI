package com.qpixelai.app;

import android.content.Context;
import android.content.Intent;
import android.os.Bundle;
import android.service.voice.VoiceInteractionSession;
import android.service.voice.VoiceInteractionSessionService;

/**
 * Handles system Assistant triggers (long-press power button / corner swipe)
 * and launches the local QAI chat interface in voice-assist listening mode.
 */
public class QaiVoiceInteractionSessionService extends VoiceInteractionSessionService {
    @Override
    public VoiceInteractionSession onNewSession(Bundle args) {
        return new QaiSession(this);
    }

    private static class QaiSession extends VoiceInteractionSession {
        QaiSession(Context context) {
            super(context);
        }

        @Override
        public void onShow(Bundle args, int showFlags) {
            super.onShow(args, showFlags);
            Intent i = new Intent(getContext(), MainActivity.class);
            i.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK | Intent.FLAG_ACTIVITY_SINGLE_TOP);
            i.putExtra(MainActivity.EXTRA_LAUNCH_VOICE_ASSIST, true);
            getContext().startActivity(i);
            hide();
        }
    }
}
