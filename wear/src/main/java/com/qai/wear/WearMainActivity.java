package com.qai.wear;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.drawable.GradientDrawable;
import android.net.nsd.NsdManager;
import android.net.nsd.NsdServiceInfo;
import android.os.Bundle;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import com.qpixelai.app.QaiFaceView;
import com.qpixelai.app.QaiIconView;
import com.qpixelai.app.QaiVoiceManager;

import org.json.JSONObject;

import java.io.ByteArrayOutputStream;
import java.io.InputStream;
import java.io.OutputStream;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

/**
 * Q AI Wear OS Watch Companion App.
 * Minimalist OLED eyes-to-wave interface matching QAI-P11 and QAI-S25 with custom
 * vector icons and zero emojis. Queries the local Qwen4-35B-A3B model and triggers
 * device tool actions running on your paired phone over Wi-Fi / Tailscale.
 */
public class WearMainActivity extends Activity {
    private static final int REQ_MIC = 3001;
    private static final int COL_BG = 0xFF000000;
    private static final int COL_SURFACE = 0xFF0E1726;
    private static final int COL_CYAN = 0xFF22D3EE;
    private static final int COL_GREEN = 0xFF10B981;
    private static final int COL_RED = 0xFFEF4444;
    private static final int COL_TEXT = 0xFFF8FAFC;
    private static final int COL_MUTED = 0xFF94A3B8;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private TextToSpeech tts;
    private boolean ttsReady = false;
    private boolean speakReplies = true;
    private SpeechRecognizer sr;
    private boolean listening = false;
    private boolean querying = false;

    private String phoneHost = "";
    private int phonePort = 8080;
    private String apiKey = "";

    private NsdManager nsd;
    private NsdManager.DiscoveryListener discListener;

    private View statusDot;
    private TextView statusText;
    private QaiFaceView faceView;
    private TextView replyText;
    private FrameLayout micBtnWrap;
    private QaiIconView micIcon;
    private QaiIconView spkIcon;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        SharedPreferences p = getSharedPreferences("qai_wear", MODE_PRIVATE);
        phoneHost = p.getString("host", "");
        phonePort = p.getInt("port", 8080);
        apiKey = p.getString("api_key", "");
        speakReplies = p.getBoolean("tts", true);

        initTts();
        buildWatchUi();
        refreshStatus();
        startPhoneDiscovery();

        if (Intent.ACTION_ASSIST.equals(getIntent().getAction())) {
            faceView.postDelayed(this::toggleListen, 250);
        }
    }

    private void buildWatchUi() {
        ScrollView sv = new ScrollView(this);
        sv.setBackgroundColor(COL_BG);
        sv.setFillViewport(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER_HORIZONTAL);
        root.setPadding(dp(12), dp(14), dp(12), dp(20));

        /* Compact connection indicator with real dot (no emoji/glyph) */
        LinearLayout statusRow = new LinearLayout(this);
        statusRow.setOrientation(LinearLayout.HORIZONTAL);
        statusRow.setGravity(Gravity.CENTER);
        statusDot = new View(this);
        LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(dp(6), dp(6));
        dLp.rightMargin = dp(5);
        statusRow.addView(statusDot, dLp);

        statusText = new TextView(this);
        statusText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10f);
        statusText.setSingleLine(true);
        statusRow.addView(statusText);
        root.addView(statusRow);

        /* Cute OLED Eyes / Thinking Wave */
        faceView = new QaiFaceView(this);
        faceView.setOnClickListener(v -> toggleListen());
        LinearLayout.LayoutParams fLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(104));
        fLp.topMargin = dp(2);
        root.addView(faceView, fLp);

        replyText = new TextView(this);
        replyText.setText("Tap eyes to speak");
        replyText.setTextColor(COL_TEXT);
        replyText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        replyText.setGravity(Gravity.CENTER);
        replyText.setLineSpacing(dp(2), 1f);
        replyText.setPadding(dp(4), 0, dp(4), dp(10));
        root.addView(replyText);

        /* Minimalist vector icon action row */
        LinearLayout actions = new LinearLayout(this);
        actions.setOrientation(LinearLayout.HORIZONTAL);
        actions.setGravity(Gravity.CENTER);

        FrameLayout cfgWrap = makeIconCircle(QaiIconView.Icon.SETTINGS, COL_MUTED, COL_SURFACE, 36);
        cfgWrap.setOnClickListener(v -> showSettingsDialog());
        actions.addView(cfgWrap);

        View gap1 = new View(this);
        actions.addView(gap1, new LinearLayout.LayoutParams(dp(10), 1));

        micBtnWrap = new FrameLayout(this);
        micBtnWrap.setBackground(circleBg(0xFF1D4ED8));
        micIcon = new QaiIconView(this, QaiIconView.Icon.MIC, Color.WHITE);
        micBtnWrap.addView(micIcon, new FrameLayout.LayoutParams(dp(20), dp(20), Gravity.CENTER));
        micBtnWrap.setOnClickListener(v -> toggleListen());
        actions.addView(micBtnWrap, new LinearLayout.LayoutParams(dp(42), dp(42)));

        View gap2 = new View(this);
        actions.addView(gap2, new LinearLayout.LayoutParams(dp(10), 1));

        FrameLayout spkWrap = new FrameLayout(this);
        spkWrap.setBackground(circleBg(COL_SURFACE));
        spkIcon = new QaiIconView(this,
                speakReplies ? QaiIconView.Icon.SPEAKER_ON : QaiIconView.Icon.SPEAKER_OFF,
                speakReplies ? COL_CYAN : COL_MUTED);
        spkWrap.addView(spkIcon, new FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER));
        spkWrap.setOnClickListener(v -> {
            speakReplies = !speakReplies;
            getSharedPreferences("qai_wear", MODE_PRIVATE).edit().putBoolean("tts", speakReplies).apply();
            if (!speakReplies && tts != null && ttsReady) tts.stop();
            spkIcon.setIcon(speakReplies ? QaiIconView.Icon.SPEAKER_ON : QaiIconView.Icon.SPEAKER_OFF);
            spkIcon.setTint(speakReplies ? COL_CYAN : COL_MUTED);
        });
        actions.addView(spkWrap, new LinearLayout.LayoutParams(dp(36), dp(36)));

        root.addView(actions);
        sv.addView(root);
        setContentView(sv);
    }

    private void refreshStatus() {
        boolean connected = !phoneHost.isEmpty();
        statusDot.setBackground(circleBg(connected ? COL_GREEN : COL_MUTED));
        statusText.setText(connected ? (phoneHost + ":" + phonePort) : "Searching phone...");
        statusText.setTextColor(connected ? COL_GREEN : COL_MUTED);
    }

    private void initTts() {
        tts = new TextToSpeech(this, st -> {
            if (st == TextToSpeech.SUCCESS) {
                QaiVoiceManager.applyTo(tts, getSharedPreferences("qai_wear", MODE_PRIVATE));
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override public void onStart(String id) {
                        runOnUiThread(() -> {
                            if (faceView != null && !listening && !querying) {
                                faceView.setState(QaiFaceView.STATE_SPEAKING);
                            }
                        });
                    }
                    @Override public void onDone(String id) {
                        runOnUiThread(() -> {
                            if (faceView != null && !listening && !querying) {
                                faceView.setState(QaiFaceView.STATE_IDLE);
                            }
                        });
                    }
                    @Override public void onError(String id) {
                        runOnUiThread(() -> {
                            if (faceView != null && !listening && !querying) {
                                faceView.setState(QaiFaceView.STATE_IDLE);
                            }
                        });
                    }
                });
                ttsReady = true;
            }
        });
    }

    private void startPhoneDiscovery() {
        try {
            nsd = (NsdManager) getSystemService(NSD_SERVICE);
            if (nsd == null) return;
            discListener = new NsdManager.DiscoveryListener() {
                @Override public void onDiscoveryStarted(String t) {}
                @Override public void onStartDiscoveryFailed(String t, int e) {}
                @Override public void onStopDiscoveryFailed(String t, int e) {}
                @Override public void onDiscoveryStopped(String t) {}
                @Override public void onServiceLost(NsdServiceInfo info) {}
                @Override public void onServiceFound(NsdServiceInfo info) {
                    if (info.getServiceType() != null && info.getServiceType().contains("_qai")) {
                        nsd.resolveService(info, new NsdManager.ResolveListener() {
                            @Override public void onResolveFailed(NsdServiceInfo s, int e) {}
                            @Override public void onServiceResolved(NsdServiceInfo s) {
                                if (s.getHost() != null) {
                                    phoneHost = s.getHost().getHostAddress();
                                    phonePort = s.getPort();
                                    getSharedPreferences("qai_wear", MODE_PRIVATE).edit()
                                            .putString("host", phoneHost).putInt("port", phonePort).apply();
                                    runOnUiThread(WearMainActivity.this::refreshStatus);
                                }
                            }
                        });
                    }
                }
            };
            nsd.discoverServices("_qai._tcp.", NsdManager.PROTOCOL_DNS_SD, discListener);
        } catch (Exception ignored) {
        }
    }

    private void toggleListen() {
        if (listening) {
            if (sr != null) sr.stopListening();
            setListening(false);
            return;
        }
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            requestPermissions(new String[] { Manifest.permission.RECORD_AUDIO }, REQ_MIC);
            return;
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Toast.makeText(this, "Speech recognizer unavailable", Toast.LENGTH_SHORT).show();
            return;
        }
        if (ttsReady && tts != null) tts.stop();
        if (sr == null) {
            sr = SpeechRecognizer.createSpeechRecognizer(this);
            sr.setRecognitionListener(new RecognitionListener() {
                @Override public void onReadyForSpeech(Bundle b) { setListening(true); }
                @Override public void onBeginningOfSpeech() {}
                @Override public void onRmsChanged(float r) { if (faceView != null) faceView.setRmsLevel(r); }
                @Override public void onBufferReceived(byte[] b) {}
                @Override public void onEndOfSpeech() { setListening(false); }
                @Override public void onEvent(int t, Bundle b) {}
                @Override public void onError(int e) { setListening(false); }
                @Override public void onPartialResults(Bundle b) {
                    ArrayList<String> l = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (l != null && !l.isEmpty()) replyText.setText(l.get(0));
                }
                @Override public void onResults(Bundle b) {
                    setListening(false);
                    ArrayList<String> l = b.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (l != null && !l.isEmpty()) sendQueryToPhone(l.get(0).trim());
                }
            });
        }
        Intent i = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        i.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        i.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        setListening(true);
        sr.startListening(i);
    }

    private void setListening(boolean on) {
        listening = on;
        runOnUiThread(() -> {
            micIcon.setIcon(on ? QaiIconView.Icon.STOP : QaiIconView.Icon.MIC);
            micBtnWrap.setBackground(circleBg(on ? COL_RED : 0xFF1D4ED8));
            if (on) {
                faceView.setState(QaiFaceView.STATE_LISTENING);
                replyText.setText("Listening...");
            } else if (!querying) {
                faceView.setState(QaiFaceView.STATE_IDLE);
            }
        });
    }

    private void sendQueryToPhone(String prompt) {
        if (phoneHost.isEmpty()) {
            replyText.setText("Phone not found. Start Bridge on phone or tap settings.");
            faceView.setState(QaiFaceView.STATE_IDLE);
            return;
        }
        querying = true;
        faceView.setState(QaiFaceView.STATE_THINKING);
        replyText.setText("Thinking...");
        executor.execute(() -> {
            try {
                URL url = new URL("http://" + phoneHost + ":" + phonePort + "/v1/wear/query");
                HttpURLConnection c = (HttpURLConnection) url.openConnection();
                c.setRequestMethod("POST");
                c.setDoOutput(true);
                c.setConnectTimeout(6000);
                c.setReadTimeout(90000);
                c.setRequestProperty("Content-Type", "application/json");
                if (!apiKey.isEmpty()) c.setRequestProperty("Authorization", "Bearer " + apiKey);

                JSONObject body = new JSONObject();
                body.put("prompt", prompt);
                body.put("execute_tools", true);
                byte[] bytes = body.toString().getBytes(StandardCharsets.UTF_8);
                try (OutputStream os = c.getOutputStream()) { os.write(bytes); }

                int code = c.getResponseCode();
                InputStream in = (code < 400) ? c.getInputStream() : c.getErrorStream();
                ByteArrayOutputStream bos = new ByteArrayOutputStream();
                byte[] buf = new byte[4096];
                int n;
                while ((n = in.read(buf)) > 0) bos.write(buf, 0, n);
                String respStr = new String(bos.toByteArray(), StandardCharsets.UTF_8);
                c.disconnect();

                JSONObject resp = new JSONObject(respStr);
                String reply = resp.optString("reply", respStr);
                String tool = resp.optString("tool_executed", "");
                String prefix = tool.isEmpty() ? "" : (tool + ": ");

                runOnUiThread(() -> {
                    querying = false;
                    faceView.setState(QaiFaceView.STATE_IDLE);
                    replyText.setText(prefix + reply);
                    if (speakReplies && ttsReady && tts != null) {
                        tts.speak(reply, TextToSpeech.QUEUE_FLUSH, null, "wear_reply");
                    }
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    querying = false;
                    faceView.setState(QaiFaceView.STATE_IDLE);
                    replyText.setText("Error: " + e.getMessage());
                });
            }
        });
    }

    private void showSettingsDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(12), dp(8), dp(12), dp(4));

        EditText hostIn = new EditText(this);
        hostIn.setText(phoneHost);
        hostIn.setHint("Phone IP");
        hostIn.setTextColor(COL_TEXT);
        box.addView(hostIn);

        EditText portIn = new EditText(this);
        portIn.setText(String.valueOf(phonePort));
        portIn.setHint("Port (8080)");
        portIn.setTextColor(COL_TEXT);
        box.addView(portIn);

        EditText keyIn = new EditText(this);
        keyIn.setText(apiKey);
        keyIn.setHint("Optional API Key");
        keyIn.setTextColor(COL_TEXT);
        box.addView(keyIn);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Phone Bridge")
                .setView(box)
                .setNeutralButton("AI Voice", (d, w) -> showVoiceDialog())
                .setNegativeButton("Close", null)
                .setPositiveButton("Save", (d, w) -> {
                    phoneHost = hostIn.getText().toString().trim();
                    try { phonePort = Integer.parseInt(portIn.getText().toString().trim()); }
                    catch (Exception ignored) { phonePort = 8080; }
                    apiKey = keyIn.getText().toString().trim();
                    getSharedPreferences("qai_wear", MODE_PRIVATE).edit()
                            .putString("host", phoneHost).putInt("port", phonePort).putString("api_key", apiKey).apply();
                    refreshStatus();
                })
                .show();
    }

    private void showVoiceDialog() {
        final SharedPreferences prefs = getSharedPreferences("qai_wear", MODE_PRIVATE);
        int current = QaiVoiceManager.getPresetIndex(
                prefs.getString(QaiVoiceManager.PREF_PRESET_ID, QaiVoiceManager.PRESETS[0].id));
        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("AI Voice")
                .setSingleChoiceItems(QaiVoiceManager.getPresetLabels(), current, (d, which) -> {
                    QaiVoiceManager.Preset preset = QaiVoiceManager.PRESETS[which];
                    prefs.edit().putString(QaiVoiceManager.PREF_PRESET_ID, preset.id).apply();
                    if (ttsReady && tts != null) QaiVoiceManager.preview(tts, "", preset.id);
                })
                .setPositiveButton("Done", null)
                .show();
    }

    private FrameLayout makeIconCircle(QaiIconView.Icon icon, int tint, int fill, int sizeDp) {
        FrameLayout f = new FrameLayout(this);
        f.setBackground(circleBg(fill));
        QaiIconView iv = new QaiIconView(this, icon, tint);
        f.addView(iv, new FrameLayout.LayoutParams(dp(18), dp(18), Gravity.CENTER));
        f.setLayoutParams(new LinearLayout.LayoutParams(dp(sizeDp), dp(sizeDp)));
        return f;
    }

    private GradientDrawable circleBg(int fill) {
        GradientDrawable d = new GradientDrawable();
        d.setShape(GradientDrawable.OVAL);
        d.setColor(fill);
        return d;
    }

    private int dp(int v) { return Math.round(v * getResources().getDisplayMetrics().density); }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        try { if (nsd != null && discListener != null) nsd.stopServiceDiscovery(discListener); } catch (Exception ignored) {}
        if (sr != null) sr.destroy();
        if (tts != null) { tts.stop(); tts.shutdown(); }
        executor.shutdownNow();
    }
}
