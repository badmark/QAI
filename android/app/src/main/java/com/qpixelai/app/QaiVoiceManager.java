package com.qpixelai.app;

import android.content.SharedPreferences;
import android.speech.tts.TextToSpeech;
import android.speech.tts.Voice;

import java.util.ArrayList;
import java.util.Collections;
import java.util.Comparator;
import java.util.List;
import java.util.Locale;
import java.util.Set;

/**
 * Shared zero-dependency AI Voice selector for QAI-P11, QAI-S25, and QAI-WearOS.
 * Supports both:
 *   1. Installed on-device/network TextToSpeech voices (via tts.getVoices()).
 *   2. Curated tone presets (pitch & speech rate) so users always have multiple
 *      distinct AI voices even on minimal TTS installations.
 */
public final class QaiVoiceManager {
    public static final String PREF_VOICE_NAME = "tts_voice_name";
    public static final String PREF_PRESET_ID  = "tts_preset_id";

    public static final class Preset {
        public final String id;
        public final String label;
        public final float rate;
        public final float pitch;

        public Preset(String id, String label, float rate, float pitch) {
            this.id = id;
            this.label = label;
            this.rate = rate;
            this.pitch = pitch;
        }
    }

    public static final Preset[] PRESETS = new Preset[] {
        new Preset("nova",   "Nova (Balanced)", 1.06f, 1.00f),
        new Preset("bright", "Aria (Bright)",   1.10f, 1.15f),
        new Preset("calm",   "Sage (Calm)",     0.93f, 0.96f),
        new Preset("deep",   "Atlas (Deep)",    0.98f, 0.82f),
        new Preset("crisp",  "Echo (Fast)",     1.24f, 1.03f)
    };

    private QaiVoiceManager() {}

    public static Preset getPreset(String id) {
        if (id != null) {
            for (Preset p : PRESETS) {
                if (p.id.equals(id)) return p;
            }
        }
        return PRESETS[0];
    }

    public static String[] getPresetLabels() {
        String[] labels = new String[PRESETS.length];
        for (int i = 0; i < PRESETS.length; i++) labels[i] = PRESETS[i].label;
        return labels;
    }

    public static int getPresetIndex(String id) {
        for (int i = 0; i < PRESETS.length; i++) {
            if (PRESETS[i].id.equals(id)) return i;
        }
        return 0;
    }

    /** Returns sorted installed TTS voices matching the device language (fallback: English, then all). */
    public static List<Voice> getAvailableVoices(TextToSpeech tts) {
        List<Voice> result = new ArrayList<>();
        if (tts == null) return result;
        Set<Voice> all;
        try {
            all = tts.getVoices();
        } catch (Exception e) {
            return result;
        }
        if (all == null || all.isEmpty()) return result;

        String sysLang = Locale.getDefault().getLanguage();
        List<Voice> sameLang = new ArrayList<>();
        List<Voice> english = new ArrayList<>();
        for (Voice v : all) {
            if (v == null || v.getLocale() == null) continue;
            if (v.getLocale().getLanguage().equalsIgnoreCase(sysLang)) sameLang.add(v);
            if ("en".equalsIgnoreCase(v.getLocale().getLanguage())) english.add(v);
        }

        if (!sameLang.isEmpty()) result.addAll(sameLang);
        else if (!english.isEmpty()) result.addAll(english);
        else result.addAll(all);

        Collections.sort(result, new Comparator<Voice>() {
            @Override
            public int compare(Voice a, Voice b) {
                int localCmp = Boolean.compare(a.isNetworkConnectionRequired(), b.isNetworkConnectionRequired());
                if (localCmp != 0) return localCmp;
                int qCmp = Integer.compare(b.getQuality(), a.getQuality());
                if (qCmp != 0) return qCmp;
                return a.getName().compareToIgnoreCase(b.getName());
            }
        });

        /* Cap to 20 cleanest voices so dialogs stay snappy */
        if (result.size() > 20) return new ArrayList<>(result.subList(0, 20));
        return result;
    }

    public static String friendlyVoiceLabel(Voice v, int index) {
        if (v == null) return "System Default";
        String locale = v.getLocale() != null ? v.getLocale().getDisplayName(Locale.getDefault()) : "";
        String mode = v.isNetworkConnectionRequired() ? "Online" : "Offline";
        String shortName = v.getName();
        int dash = shortName.lastIndexOf('-');
        if (dash >= 0 && dash + 1 < shortName.length()) {
            shortName = shortName.substring(dash + 1);
        }
        shortName = shortName.replace("_", " ").toUpperCase(Locale.US);
        if (locale.isEmpty()) return String.format(Locale.US, "Voice %d · %s (%s)", index + 1, shortName, mode);
        return String.format(Locale.US, "Voice %d · %s (%s · %s)", index + 1, shortName, locale, mode);
    }

    public static void applyTo(TextToSpeech tts, SharedPreferences prefs) {
        if (tts == null || prefs == null) return;
        String voiceName = prefs.getString(PREF_VOICE_NAME, "");
        String presetId = prefs.getString(PREF_PRESET_ID, PRESETS[0].id);
        applyVoiceAndPreset(tts, voiceName, presetId);
    }

    public static void applyVoiceAndPreset(TextToSpeech tts, String voiceName, String presetId) {
        if (tts == null) return;
        Preset p = getPreset(presetId);
        tts.setSpeechRate(p.rate);
        tts.setPitch(p.pitch);
        if (voiceName != null && !voiceName.isEmpty()) {
            try {
                Set<Voice> all = tts.getVoices();
                if (all != null) {
                    for (Voice v : all) {
                        if (voiceName.equals(v.getName())) {
                            tts.setVoice(v);
                            return;
                        }
                    }
                }
            } catch (Exception ignored) {}
        }
        try { tts.setLanguage(Locale.US); } catch (Exception ignored) {}
    }

    public static void preview(TextToSpeech tts, String voiceName, String presetId) {
        if (tts == null) return;
        applyVoiceAndPreset(tts, voiceName, presetId);
        Preset p = getPreset(presetId);
        String sample = "Hello, I am " + p.label.split(" ")[0] + ", your local Q AI assistant.";
        tts.speak(sample, TextToSpeech.QUEUE_FLUSH, null, "qai_voice_preview");
    }

    public static String summary(SharedPreferences prefs) {
        if (prefs == null) return PRESETS[0].label;
        Preset p = getPreset(prefs.getString(PREF_PRESET_ID, PRESETS[0].id));
        String vn = prefs.getString(PREF_VOICE_NAME, "");
        if (vn.isEmpty()) return p.label + " · System Default";
        int dash = vn.lastIndexOf('-');
        String shortName = (dash >= 0 && dash + 1 < vn.length()) ? vn.substring(dash + 1) : vn;
        return p.label + " · " + shortName.toUpperCase(Locale.US);
    }
}
