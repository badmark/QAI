package com.qai.wear;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.nsd.NsdManager;
import android.net.nsd.NsdServiceInfo;
import android.os.Bundle;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.util.TypedValue;
import android.view.Gravity;
import android.widget.Button;
import android.widget.EditText;
import android.widget.LinearLayout;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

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
 * Queries the local Qwen4-35B-A3B model and triggers device tool actions running
 * on your paired Pixel 11 Pro (QAI-P11) or Galaxy S25 (QAI-S25) over Wi-Fi / Tailscale.
 * Auto-discovers the phone using NSD (`_qai._tcp.`).
 */
public class WearMainActivity extends Activity {
    private static final int REQ_MIC = 3001;
    private static final int COL_BG = 0xFF000000;
    private static final int COL_BLUE = 0xFF3B82F6;
    private static final int COL_CYAN = 0xFF06B6D4;
    private static final int COL_GREEN = 0xFF10B981;
    private static final int COL_TEXT = 0xFFF8FAFC;
    private static final int COL_MUTED = 0xFF94A3B8;

    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private TextToSpeech tts;
    private boolean ttsReady = false;
    private boolean speakReplies = true;
    private SpeechRecognizer sr;
    private boolean listening = false;

    private String phoneHost = "";
    private int phonePort = 8080;
    private String apiKey = "";

    private NsdManager nsd;
    private NsdManager.DiscoveryListener discListener;

    private TextView statusText;
    private Button orbBtn;
    private TextView replyText;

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
        startPhoneDiscovery();

        if (Intent.ACTION_ASSIST.equals(getIntent().getAction())) {
            orbBtn.postDelayed(this::toggleListen, 250);
        }
    }

    private void buildWatchUi() {
        ScrollView sv = new ScrollView(this);
        sv.setBackgroundColor(COL_BG);
        sv.setFillViewport(true);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setGravity(Gravity.CENTER_HORIZONTAL);
        root.setPadding(dp(14), dp(18), dp(14), dp(22));

        statusText = new TextView(this);
        statusText.setText(phoneHost.isEmpty() ? "Searching for phone..." : ("● " + phoneHost + ":" + phonePort));
        statusText.setTextColor(phoneHost.isEmpty() ? COL_MUTED : COL_GREEN);
        statusText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 10.5f);
        statusText.setGravity(Gravity.CENTER);
        root.addView(statusText);

        orbBtn = new Button(this);
        orbBtn.setText("Q\nTap");
        orbBtn.setAllCaps(false);
        orbBtn.setTextColor(Color.WHITE);
        orbBtn.setTypeface(Typeface.DEFAULT_BOLD);
        orbBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        orbBtn.setBackground(roundGrad(COL_BLUE, COL_CYAN, dp(48)));
        LinearLayout.LayoutParams oLp = new LinearLayout.LayoutParams(dp(92), dp(92));
        oLp.topMargin = dp(10);
        oLp.bottomMargin = dp(10);
        orbBtn.setOnClickListener(v -> toggleListen());
        root.addView(orbBtn, oLp);

        replyText = new TextView(this);
        replyText.setText("Ask QAI on your phone or say a device command.");
        replyText.setTextColor(COL_TEXT);
        replyText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        replyText.setGravity(Gravity.CENTER);
        replyText.setPadding(dp(6), dp(2), dp(6), dp(12));
        root.addView(replyText);

        Button cfgBtn = new Button(this);
        cfgBtn.setText("Phone Setup");
        cfgBtn.setAllCaps(false);
        cfgBtn.setTextColor(COL_CYAN);
        cfgBtn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        cfgBtn.setBackground(roundSolid(0xFF141B29, dp(16)));
        cfgBtn.setPadding(dp(12), dp(6), dp(12), dp(6));
        cfgBtn.setOnClickListener(v -> showSettingsDialog());
        root.addView(cfgBtn);

        sv.addView(root);
        setContentView(sv);
    }

    private void initTts() {
        tts = new TextToSpeech(this, st -> {
            if (st == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.US);
                tts.setSpeechRate(1.08f);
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
                                    runOnUiThread(() -> {
                                        statusText.setText("● " + phoneHost + ":" + phonePort);
                                        statusText.setTextColor(COL_GREEN);
                                    });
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
                @Override public void onRmsChanged(float r) {}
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
            orbBtn.setText(on ? "■\nStop" : "Q\nTap");
            orbBtn.setBackground(roundGrad(on ? 0xFFEF4444 : COL_BLUE, on ? 0xFFF97316 : COL_CYAN, dp(48)));
        });
    }

    private void sendQueryToPhone(String prompt) {
        if (phoneHost.isEmpty()) {
            replyText.setText("Phone not found. Enable Bridge in Studio tab or tap Phone Setup.");
            return;
        }
        replyText.setText("Asking phone: \"" + prompt + "\"...");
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
                String prefix = tool.isEmpty() ? "" : ("⚡ " + tool + "\n");

                runOnUiThread(() -> {
                    replyText.setText(prefix + reply);
                    if (speakReplies && ttsReady && tts != null) {
                        tts.speak(reply, TextToSpeech.QUEUE_FLUSH, null, "wear_reply");
                    }
                });
            } catch (Exception e) {
                runOnUiThread(() -> replyText.setText("Error: " + e.getMessage()));
            }
        });
    }

    private void showSettingsDialog() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(12), dp(8), dp(12), dp(4));

        EditText hostIn = new EditText(this);
        hostIn.setText(phoneHost);
        hostIn.setHint("Phone IP (e.g. 192.168.1.50)");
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
                .setNegativeButton("Close", null)
                .setPositiveButton("Save", (d, w) -> {
                    phoneHost = hostIn.getText().toString().trim();
                    try { phonePort = Integer.parseInt(portIn.getText().toString().trim()); } catch (Exception ignored) { phonePort = 8080; }
                    apiKey = keyIn.getText().toString().trim();
                    getSharedPreferences("qai_wear", MODE_PRIVATE).edit()
                            .putString("host", phoneHost).putInt("port", phonePort).putString("api_key", apiKey).apply();
                    statusText.setText(phoneHost.isEmpty() ? "Searching..." : ("● " + phoneHost + ":" + phonePort));
                    statusText.setTextColor(phoneHost.isEmpty() ? COL_MUTED : COL_GREEN);
                })
                .show();
    }

    private GradientDrawable roundGrad(int c1, int c2, int r) {
        GradientDrawable d = new GradientDrawable(GradientDrawable.Orientation.TL_BR, new int[] { c1, c2 });
        d.setCornerRadius(r);
        return d;
    }

    private GradientDrawable roundSolid(int c, int r) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(c);
        d.setCornerRadius(r);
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
