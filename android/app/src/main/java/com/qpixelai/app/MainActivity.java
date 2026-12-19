package com.qpixelai.app;

import android.Manifest;
import android.app.Activity;
import android.content.ClipData;
import android.content.ClipboardManager;
import android.content.Context;
import android.content.Intent;
import android.content.IntentFilter;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.media.MediaScannerConnection;
import android.net.Uri;
import android.os.BatteryManager;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.Settings;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.speech.tts.UtteranceProgressListener;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.FrameLayout;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * QAI — Studio-grade On-Device AI Assistant (Chat · Voice · Tools · Studio).
 * Runs Qwen4-35B-A3B locally, executes Android device actions via tool calling,
 * generates offline images via stable-diffusion.cpp, serves OpenAI-compatible HTTP APIs,
 * and bridges live voice queries from Wear OS smartwatches.
 */
public class MainActivity extends Activity {
    public static final String EXTRA_LAUNCH_VOICE_ASSIST = "com.qpixelai.app.VOICE_ASSIST";
    private static final int REQ_AUDIO_PERM = 2001;
    private static final int REQ_PICK_IMAGE = 2002;

    /* Device identity constants (customized per fork: QAI-P11 vs QAI-S25) */
    private static final String APP_BRAND    = "QAI-P11";
    private static final String DEVICE_SHORT = "Pixel 11 Pro · Tensor G6";
    private static final String DEVICE_FULL  = "Pixel 11 Pro (Tensor G6)";

    private static final int TAB_CHAT   = 0;
    private static final int TAB_VOICE  = 1;
    private static final int TAB_TOOLS  = 2;
    private static final int TAB_STUDIO = 3;

    private final Qwen4Runtime runtime = new Qwen4Runtime();
    private final ImageGenRuntime imageRuntime = new ImageGenRuntime();
    private OpenAiServer apiServer;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final ExecutorService imageExecutor = Executors.newSingleThreadExecutor();

    private final List<Integer> conversationTokens = new ArrayList<>();
    private final List<ChatExporter.ChatTurn> chatHistory = new ArrayList<>();
    private boolean hasSystemPrompt = false;
    private volatile boolean generating = false;
    private volatile boolean loadingModel = false;
    private volatile boolean downloadingModel = false;
    private final AtomicBoolean downloadCancelFlag = new AtomicBoolean(false);

    private String selectedImageModelKey = ImageGenRuntime.MODEL_KEY_SDXS;
    private String imageSaveDir = ImageGenRuntime.OUTPUT_GALLERY_DIR;
    private String exportSaveDir = ChatExporter.DEFAULT_EXPORT_DIR;
    private int savedApiPort = 8080;
    private String savedApiKey = "";

    /* Voice: STT + TTS */
    private TextToSpeech tts;
    private boolean ttsReady = false;
    private boolean ttsAutoSpeak = true;
    private SpeechRecognizer speechRecognizer;
    private boolean listening = false;
    private boolean pendingVoiceAssist = false;

    /* Navigation & shared views */
    private int activeTab = TAB_CHAT;
    private View[] tabPages = new View[4];
    private TextView[] navIcons = new TextView[4];
    private TextView[] navLabels = new TextView[4];
    private LinearLayout[] navItems = new LinearLayout[4];
    private TextView headerStatusBadge;
    private Button btnTtsToggle;

    /* Chat Tab views */
    private ScrollView chatScroll;
    private LinearLayout chatContainer;
    private LinearLayout emptyHero;
    private TextView heroStatus;
    private ProgressBar heroProgress;
    private Button btnHeroAction;
    private EditText promptInput;
    private Button btnAttach;
    private Button btnMic;
    private Button btnSend;
    private LinearLayout attachPreviewBar;
    private ImageView attachThumb;
    private TextView attachLabel;
    private File pendingImageFile = null;

    /* Voice Tab views */
    private QaiOrbView voiceOrb;
    private TextView voiceStateLabel;
    private TextView voiceTranscript;
    private Button btnVoiceOrbAction;
    private TextView voiceWearBadge;

    /* Tools Tab views */
    private TextView toolsVitalsText;
    private LinearLayout toolsLogContainer;

    /* Studio Tab views */
    private TextView studioModelStatus;
    private ProgressBar studioRamBar;
    private Button studioModelBtn;
    private TextView studioImgStatus;
    private Button btnSelSdxs;
    private Button btnSelTurbo;
    private ProgressBar studioDlBar;
    private Button studioDlBtn;
    private TextView studioApiStatus;
    private EditText studioPortInput;
    private EditText studioKeyInput;
    private Button studioApiBtn;
    private TextView studioPathsText;
    private EditText studioImgDirIn;
    private EditText studioExpDirIn;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);

        SharedPreferences prefs = getSharedPreferences("qai_prefs", MODE_PRIVATE);
        selectedImageModelKey = prefs.getString("selected_image_model", ImageGenRuntime.MODEL_KEY_SDXS);
        imageSaveDir = prefs.getString("image_save_dir", ImageGenRuntime.OUTPUT_GALLERY_DIR);
        exportSaveDir = prefs.getString("export_save_dir", ChatExporter.DEFAULT_EXPORT_DIR);
        savedApiPort = prefs.getInt("api_port", 8080);
        savedApiKey = prefs.getString("api_key", "");

        imageRuntime.setSelectedModelKey(selectedImageModelKey);
        imageRuntime.setOutputDirPath(imageSaveDir);
        apiServer = new OpenAiServer(getApplicationContext(), runtime, imageRuntime, DEVICE_FULL);

        Window w = getWindow();
        w.setStatusBarColor(QaiTheme.BG_ABYSS);
        w.setNavigationBarColor(QaiTheme.BG_SURFACE);

        initTts();
        buildRootUi();
        refreshAllState();
        handleAssistIntent(getIntent());
    }

    @Override
    protected void onNewIntent(Intent intent) {
        super.onNewIntent(intent);
        setIntent(intent);
        handleAssistIntent(intent);
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshAllState();
    }

    private void handleAssistIntent(Intent intent) {
        if (intent == null) return;
        String action = intent.getAction();
        boolean isAssist = intent.getBooleanExtra(EXTRA_LAUNCH_VOICE_ASSIST, false)
                || Intent.ACTION_ASSIST.equals(action)
                || Intent.ACTION_VOICE_COMMAND.equals(action);
        if (isAssist) {
            intent.removeExtra(EXTRA_LAUNCH_VOICE_ASSIST);
            ttsAutoSpeak = true;
            updateTtsButton();
            switchTab(TAB_VOICE);
            if (!runtime.isReady() && !loadingModel && hasAllFilesAccess()
                    && Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).ready) {
                startQwen4Engine();
            }
            voiceOrb.postDelayed(this::startListening, 300);
        }
    }

    /* ==================== TTS ENGINE ==================== */

    private void initTts() {
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.US);
                tts.setSpeechRate(1.06f);
                tts.setOnUtteranceProgressListener(new UtteranceProgressListener() {
                    @Override public void onStart(String id) {
                        runOnUiThread(() -> {
                            if (voiceOrb != null) voiceOrb.setState(QaiOrbView.STATE_SPEAKING);
                            if (voiceStateLabel != null) voiceStateLabel.setText("Speaking...");
                        });
                    }
                    @Override public void onDone(String id) {
                        runOnUiThread(() -> {
                            if (voiceOrb != null) voiceOrb.setState(QaiOrbView.STATE_IDLE);
                            if (voiceStateLabel != null) voiceStateLabel.setText("Tap orb to speak");
                        });
                    }
                    @Override public void onError(String id) {
                        runOnUiThread(() -> {
                            if (voiceOrb != null) voiceOrb.setState(QaiOrbView.STATE_IDLE);
                        });
                    }
                });
                ttsReady = true;
            }
        });
    }

    private void speakText(String text) {
        if (!ttsAutoSpeak || !ttsReady || tts == null || text == null || text.trim().isEmpty()) return;
        String clean = text.replaceAll("<tool_call>.*?</tool_call>", "")
                .replaceAll("[*`#_~]", " ").trim();
        if (clean.isEmpty()) return;
        if (clean.length() > 1500) clean = clean.substring(0, 1500);
        tts.speak(clean, TextToSpeech.QUEUE_FLUSH, null, "qai_reply");
    }

    private void stopSpeaking() {
        if (tts != null && ttsReady) tts.stop();
        if (voiceOrb != null && !listening && !generating) voiceOrb.setState(QaiOrbView.STATE_IDLE);
    }

    /* ==================== ROOT LAYOUT & NAVIGATION ==================== */

    private void buildRootUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(QaiTheme.BG_ABYSS);

        root.setOnApplyWindowInsetsListener((v, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets sys = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(sys.left, sys.top, sys.right, sys.bottom);
            }
            return insets;
        });

        /* Sleek Top App Bar */
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(QaiTheme.BG_ABYSS);
        topBar.setPadding(dp(16), dp(12), dp(16), dp(10));

        int logoId = getResources().getIdentifier("qai_logo", "drawable", getPackageName());
        if (logoId != 0) {
            ImageView topLogo = new ImageView(this);
            topLogo.setImageResource(logoId);
            topLogo.setScaleType(ImageView.ScaleType.FIT_CENTER);
            LinearLayout.LayoutParams lLp = new LinearLayout.LayoutParams(dp(34), dp(34));
            lLp.rightMargin = dp(10);
            topBar.addView(topLogo, lLp);
        }

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);
        TextView brand = new TextView(this);
        brand.setText(APP_BRAND);
        brand.setTextColor(QaiTheme.TEXT_PRIMARY);
        brand.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f);
        brand.setTypeface(Typeface.DEFAULT_BOLD);
        brand.setLetterSpacing(0.02f);
        titleCol.addView(brand);

        TextView sub = new TextView(this);
        sub.setText(DEVICE_SHORT);
        sub.setTextColor(QaiTheme.TEXT_DIM);
        sub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        titleCol.addView(sub);
        topBar.addView(titleCol, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        headerStatusBadge = QaiTheme.badge(this, "● Offline", QaiTheme.AMBER, QaiTheme.AMBER_BG, QaiTheme.AMBER);
        headerStatusBadge.setOnClickListener(v -> switchTab(TAB_STUDIO));
        topBar.addView(headerStatusBadge);

        btnTtsToggle = QaiTheme.secondaryButton(this, "🔊", QaiTheme.BORDER, QaiTheme.CYAN);
        btnTtsToggle.setPadding(dp(10), dp(6), dp(10), dp(6));
        LinearLayout.LayoutParams tLp = new LinearLayout.LayoutParams(dp(38), dp(34));
        tLp.leftMargin = dp(8);
        btnTtsToggle.setOnClickListener(v -> {
            ttsAutoSpeak = !ttsAutoSpeak;
            if (!ttsAutoSpeak) stopSpeaking();
            updateTtsButton();
            Toast.makeText(this, ttsAutoSpeak ? "Voice replies ON" : "Voice replies muted", Toast.LENGTH_SHORT).show();
        });
        topBar.addView(btnTtsToggle, tLp);

        Button btnNew = QaiTheme.secondaryButton(this, "＋", QaiTheme.BORDER, QaiTheme.TEXT_PRIMARY);
        btnNew.setPadding(dp(10), dp(6), dp(10), dp(6));
        LinearLayout.LayoutParams nLp = new LinearLayout.LayoutParams(dp(38), dp(34));
        nLp.leftMargin = dp(6);
        btnNew.setOnClickListener(v -> resetConversation());
        topBar.addView(btnNew, nLp);

        root.addView(topBar);

        View topDiv = new View(this);
        topDiv.setBackgroundColor(QaiTheme.DIVIDER);
        root.addView(topDiv, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 1));

        /* Page Container */
        FrameLayout pageHost = new FrameLayout(this);
        tabPages[TAB_CHAT]   = buildChatPage();
        tabPages[TAB_VOICE]  = buildVoicePage();
        tabPages[TAB_TOOLS]  = buildToolsPage();
        tabPages[TAB_STUDIO] = buildStudioPage();

        for (View p : tabPages) {
            pageHost.addView(p, new FrameLayout.LayoutParams(
                    FrameLayout.LayoutParams.MATCH_PARENT, FrameLayout.LayoutParams.MATCH_PARENT));
        }
        root.addView(pageHost, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        /* Sleek Bottom Navigation Bar */
        View navDiv = new View(this);
        navDiv.setBackgroundColor(QaiTheme.DIVIDER);
        root.addView(navDiv, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 1));

        LinearLayout bottomNav = new LinearLayout(this);
        bottomNav.setOrientation(LinearLayout.HORIZONTAL);
        bottomNav.setBackgroundColor(QaiTheme.BG_SURFACE);
        bottomNav.setPadding(dp(6), dp(6), dp(6), dp(8));

        String[] icons = new String[] { "💬", "🎙", "⚡", "🎛" };
        String[] labels = new String[] { "Chat", "Voice", "Tools", "Studio" };
        for (int i = 0; i < 4; i++) {
            final int idx = i;
            LinearLayout item = new LinearLayout(this);
            item.setOrientation(LinearLayout.VERTICAL);
            item.setGravity(Gravity.CENTER);
            item.setPadding(dp(8), dp(6), dp(8), dp(6));
            item.setOnClickListener(v -> switchTab(idx));

            TextView ic = new TextView(this);
            ic.setText(icons[i]);
            ic.setTextSize(TypedValue.COMPLEX_UNIT_SP, 17f);
            ic.setGravity(Gravity.CENTER);
            item.addView(ic);

            TextView lb = new TextView(this);
            lb.setText(labels[i]);
            lb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            lb.setTypeface(Typeface.DEFAULT_BOLD);
            lb.setGravity(Gravity.CENTER);
            item.addView(lb);

            navItems[i] = item;
            navIcons[i] = ic;
            navLabels[i] = lb;
            bottomNav.addView(item, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        }
        root.addView(bottomNav);

        setContentView(root);
        switchTab(TAB_CHAT);
        updateTtsButton();
    }

    private void switchTab(int idx) {
        activeTab = idx;
        for (int i = 0; i < 4; i++) {
            tabPages[i].setVisibility(i == idx ? View.VISIBLE : View.GONE);
            boolean sel = (i == idx);
            navLabels[i].setTextColor(sel ? QaiTheme.CYAN : QaiTheme.TEXT_DIM);
            navItems[i].setBackground(sel
                    ? QaiTheme.card(this, 0xFF132238, QaiTheme.BORDER_STRONG, 14)
                    : null);
        }
        if (idx == TAB_TOOLS) refreshToolsTab();
        if (idx == TAB_STUDIO) refreshStudioTab();
        if (idx == TAB_VOICE) refreshVoiceTab();
    }

    /* ==================== TAB 1: CHAT ==================== */

    private View buildChatPage() {
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);

        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(dp(16), dp(14), dp(16), dp(14));

        emptyHero = new LinearLayout(this);
        emptyHero.setOrientation(LinearLayout.VERTICAL);
        emptyHero.setGravity(Gravity.CENTER_HORIZONTAL);
        emptyHero.setPadding(dp(8), dp(22), dp(8), dp(16));

        QaiOrbView heroOrb = new QaiOrbView(this);
        LinearLayout.LayoutParams orbLp = new LinearLayout.LayoutParams(dp(120), dp(120));
        orbLp.bottomMargin = dp(8);
        emptyHero.addView(heroOrb, orbLp);

        TextView heroTitle = new TextView(this);
        heroTitle.setText("What can I help with?");
        heroTitle.setTextColor(QaiTheme.TEXT_PRIMARY);
        heroTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 23f);
        heroTitle.setTypeface(Typeface.DEFAULT_BOLD);
        heroTitle.setGravity(Gravity.CENTER);
        emptyHero.addView(heroTitle);

        TextView heroSub = new TextView(this);
        heroSub.setText("Private Qwen4-35B-A3B · Tool Calling · Wear OS Ready");
        heroSub.setTextColor(QaiTheme.TEXT_MUTED);
        heroSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        heroSub.setGravity(Gravity.CENTER);
        heroSub.setPadding(0, dp(4), 0, dp(14));
        emptyHero.addView(heroSub);

        heroStatus = new TextView(this);
        heroStatus.setTextColor(QaiTheme.TEXT_MUTED);
        heroStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        heroStatus.setGravity(Gravity.CENTER);
        heroStatus.setPadding(0, 0, 0, dp(10));
        emptyHero.addView(heroStatus);

        heroProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        heroProgress.setIndeterminate(true);
        heroProgress.setVisibility(View.GONE);
        LinearLayout.LayoutParams hpLp = new LinearLayout.LayoutParams(dp(220), dp(5));
        hpLp.bottomMargin = dp(10);
        emptyHero.addView(heroProgress, hpLp);

        btnHeroAction = QaiTheme.primaryButton(this, "Load Qwen4-35B-A3B");
        btnHeroAction.setOnClickListener(v -> onLoadOrGrantClick());
        LinearLayout.LayoutParams haLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        haLp.bottomMargin = dp(22);
        emptyHero.addView(btnHeroAction, haLp);

        addPromptChip(emptyHero, "⚡  Turn on flashlight", "Turn on flashlight");
        addPromptChip(emptyHero, "🔋  Check battery and RAM status", "Battery and RAM status");
        addPromptChip(emptyHero, "🎨  /imagine futuristic city at dawn", "/imagine futuristic city at dawn");
        addPromptChip(emptyHero, "🧠  Explain Gated DeltaNet briefly", "Explain Gated DeltaNet linear attention in 3 sentences.");

        chatContainer.addView(emptyHero);
        chatScroll.addView(chatContainer);
        page.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        /* Floating Glass Pill Composer with Photo Preview Chip */
        LinearLayout composerWrap = new LinearLayout(this);
        composerWrap.setOrientation(LinearLayout.VERTICAL);
        composerWrap.setPadding(dp(12), dp(6), dp(12), dp(10));

        attachPreviewBar = new LinearLayout(this);
        attachPreviewBar.setOrientation(LinearLayout.HORIZONTAL);
        attachPreviewBar.setGravity(Gravity.CENTER_VERTICAL);
        attachPreviewBar.setBackground(QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.CYAN, 14));
        attachPreviewBar.setPadding(dp(8), dp(6), dp(10), dp(6));
        attachPreviewBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams apLp = matchWrap();
        apLp.bottomMargin = dp(6);

        attachThumb = new ImageView(this);
        attachThumb.setScaleType(ImageView.ScaleType.CENTER_CROP);
        LinearLayout.LayoutParams thLp = new LinearLayout.LayoutParams(dp(42), dp(42));
        thLp.rightMargin = dp(10);
        attachPreviewBar.addView(attachThumb, thLp);

        attachLabel = new TextView(this);
        attachLabel.setText("Image attached for Qwen4 Vision");
        attachLabel.setTextColor(QaiTheme.TEXT_SECOND);
        attachLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        attachPreviewBar.addView(attachLabel, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        Button btnClearImg = QaiTheme.secondaryButton(this, "×", QaiTheme.BORDER, QaiTheme.TEXT_PRIMARY);
        btnClearImg.setPadding(dp(10), dp(4), dp(10), dp(4));
        btnClearImg.setOnClickListener(v -> clearAttachedImage());
        attachPreviewBar.addView(btnClearImg);
        composerWrap.addView(attachPreviewBar, apLp);

        LinearLayout pill = new LinearLayout(this);
        pill.setOrientation(LinearLayout.HORIZONTAL);
        pill.setGravity(Gravity.CENTER_VERTICAL);
        pill.setBackground(QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.BORDER_STRONG, 28));
        pill.setPadding(dp(6), dp(5), dp(6), dp(5));

        btnAttach = QaiTheme.secondaryButton(this, "📷", QaiTheme.BORDER, QaiTheme.TEXT_PRIMARY);
        btnAttach.setBackground(QaiTheme.rippleCard(this, QaiTheme.BG_CARD_ALT, QaiTheme.BORDER, 20));
        btnAttach.setPadding(0, 0, 0, 0);
        btnAttach.setOnClickListener(v -> openImagePicker());
        LinearLayout.LayoutParams attLp = new LinearLayout.LayoutParams(dp(40), dp(40));
        attLp.rightMargin = dp(4);
        pill.addView(btnAttach, attLp);

        btnMic = QaiTheme.secondaryButton(this, "🎙", QaiTheme.BORDER, QaiTheme.TEXT_PRIMARY);
        btnMic.setBackground(QaiTheme.rippleCard(this, QaiTheme.BG_CARD_ALT, QaiTheme.BORDER, 20));
        btnMic.setPadding(0, 0, 0, 0);
        btnMic.setOnClickListener(v -> toggleVoiceInput());
        pill.addView(btnMic, new LinearLayout.LayoutParams(dp(40), dp(40)));

        promptInput = new EditText(this);
        promptInput.setHint("Ask, run a tool, or /imagine...");
        promptInput.setHintTextColor(QaiTheme.TEXT_DIM);
        promptInput.setTextColor(QaiTheme.TEXT_PRIMARY);
        promptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        promptInput.setBackground(null);
        promptInput.setPadding(dp(12), dp(8), dp(10), dp(8));
        promptInput.setMaxLines(4);
        pill.addView(promptInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        btnSend = QaiTheme.primaryButton(this, "↑");
        btnSend.setBackground(QaiTheme.rippleGradient(this, QaiTheme.BLUE, QaiTheme.CYAN, 20));
        btnSend.setPadding(0, 0, 0, 0);
        btnSend.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f);
        btnSend.setOnClickListener(v -> onSendClicked());
        pill.addView(btnSend, new LinearLayout.LayoutParams(dp(42), dp(40)));

        composerWrap.addView(pill, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));
        page.addView(composerWrap);
        return page;
    }

    private void addPromptChip(LinearLayout parent, String display, String prompt) {
        TextView chip = new TextView(this);
        chip.setText(display);
        chip.setTextColor(QaiTheme.TEXT_SECOND);
        chip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        chip.setBackground(QaiTheme.rippleCard(this, QaiTheme.BG_SURFACE, QaiTheme.BORDER, 14));
        chip.setPadding(dp(16), dp(12), dp(16), dp(12));
        chip.setOnClickListener(v -> handleUserInput(prompt));
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        parent.addView(chip, lp);
    }

    /* ==================== TAB 2: VOICE ASSISTANT ==================== */

    private View buildVoicePage() {
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setGravity(Gravity.CENTER_HORIZONTAL);
        page.setPadding(dp(20), dp(24), dp(20), dp(20));

        voiceWearBadge = QaiTheme.badge(this, "⌚ Wear OS Bridge: Off", QaiTheme.TEXT_MUTED, QaiTheme.BG_CARD, QaiTheme.BORDER);
        voiceWearBadge.setOnClickListener(v -> switchTab(TAB_STUDIO));
        page.addView(voiceWearBadge);

        voiceOrb = new QaiOrbView(this);
        LinearLayout.LayoutParams oLp = new LinearLayout.LayoutParams(dp(240), dp(240));
        oLp.topMargin = dp(18);
        oLp.bottomMargin = dp(8);
        voiceOrb.setOnClickListener(v -> toggleVoiceInput());
        page.addView(voiceOrb, oLp);

        voiceStateLabel = new TextView(this);
        voiceStateLabel.setText("Tap orb to speak");
        voiceStateLabel.setTextColor(QaiTheme.TEXT_PRIMARY);
        voiceStateLabel.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f);
        voiceStateLabel.setTypeface(Typeface.DEFAULT_BOLD);
        voiceStateLabel.setGravity(Gravity.CENTER);
        page.addView(voiceStateLabel);

        voiceTranscript = new TextView(this);
        voiceTranscript.setText("Try \"Turn on flashlight\", \"Set a 5 minute timer\", or ask Qwen4 anything hands-free.");
        voiceTranscript.setTextColor(QaiTheme.TEXT_MUTED);
        voiceTranscript.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        voiceTranscript.setGravity(Gravity.CENTER);
        voiceTranscript.setPadding(dp(12), dp(12), dp(12), dp(20));
        voiceTranscript.setLineSpacing(dp(3), 1f);
        page.addView(voiceTranscript, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        btnVoiceOrbAction = QaiTheme.primaryButton(this, "Start Listening");
        btnVoiceOrbAction.setOnClickListener(v -> toggleVoiceInput());
        LinearLayout.LayoutParams vaLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        vaLp.bottomMargin = dp(10);
        page.addView(btnVoiceOrbAction, vaLp);

        Button btnSetDefault = QaiTheme.secondaryButton(this, "Set as Default Assistant (Replace Gemini)",
                QaiTheme.BORDER_STRONG, QaiTheme.CYAN);
        btnSetDefault.setOnClickListener(v -> openDefaultAssistantSettings());
        page.addView(btnSetDefault, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        return page;
    }

    private void refreshVoiceTab() {
        if (voiceWearBadge == null) return;
        if (apiServer.isRunning()) {
            voiceWearBadge.setText("⌚ Wear OS Bridge: " + OpenAiServer.getLocalIpAddress() + ":" + apiServer.getPort());
            voiceWearBadge.setTextColor(QaiTheme.GREEN);
            voiceWearBadge.setBackground(QaiTheme.card(this, QaiTheme.GREEN_BG, QaiTheme.GREEN, 20));
        } else {
            voiceWearBadge.setText("⌚ Wear OS Bridge: Tap Studio to enable");
            voiceWearBadge.setTextColor(QaiTheme.TEXT_MUTED);
            voiceWearBadge.setBackground(QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.BORDER, 20));
        }
    }

    /* ==================== TAB 3: DEVICE TOOLS ==================== */

    private View buildToolsPage() {
        ScrollView sv = new ScrollView(this);
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(16), dp(14), dp(16), dp(24));

        page.addView(QaiTheme.sectionTitle(this, "Live Device Vitals"));
        toolsVitalsText = new TextView(this);
        toolsVitalsText.setTextColor(QaiTheme.TEXT_SECOND);
        toolsVitalsText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        toolsVitalsText.setLineSpacing(dp(4), 1f);
        toolsVitalsText.setBackground(QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.BORDER, 16));
        toolsVitalsText.setPadding(dp(16), dp(14), dp(16), dp(14));
        LinearLayout.LayoutParams vLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        vLp.topMargin = dp(8);
        vLp.bottomMargin = dp(18);
        page.addView(toolsVitalsText, vLp);

        page.addView(QaiTheme.sectionTitle(this, "On-Device Tool Calling (Tap to Run)"));
        LinearLayout spacer1 = new LinearLayout(this);
        spacer1.setPadding(0, dp(8), 0, 0);
        page.addView(spacer1);

        for (int i = 0; i < DeviceToolExecutor.CATALOG.length; i += 2) {
            LinearLayout row = new LinearLayout(this);
            row.setOrientation(LinearLayout.HORIZONTAL);
            LinearLayout.LayoutParams rLp = new LinearLayout.LayoutParams(
                    LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
            rLp.bottomMargin = dp(8);

            row.addView(makeToolTile(DeviceToolExecutor.CATALOG[i]),
                    new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

            View gap = new View(this);
            row.addView(gap, new LinearLayout.LayoutParams(dp(8), 1));

            if (i + 1 < DeviceToolExecutor.CATALOG.length) {
                row.addView(makeToolTile(DeviceToolExecutor.CATALOG[i + 1]),
                        new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
            } else {
                row.addView(new View(this),
                        new LinearLayout.LayoutParams(0, 1, 1f));
            }
            page.addView(row, rLp);
        }

        LinearLayout logHdr = new LinearLayout(this);
        logHdr.setPadding(0, dp(14), 0, dp(8));
        logHdr.addView(QaiTheme.sectionTitle(this, "Recent Tool Execution Log"));
        page.addView(logHdr);

        toolsLogContainer = new LinearLayout(this);
        toolsLogContainer.setOrientation(LinearLayout.VERTICAL);
        toolsLogContainer.setBackground(QaiTheme.card(this, QaiTheme.BG_SURFACE, QaiTheme.BORDER, 14));
        toolsLogContainer.setPadding(dp(14), dp(12), dp(14), dp(12));
        page.addView(toolsLogContainer);

        sv.addView(page);
        return sv;
    }

    private View makeToolTile(DeviceToolExecutor.ToolSpec spec) {
        LinearLayout tile = new LinearLayout(this);
        tile.setOrientation(LinearLayout.VERTICAL);
        tile.setBackground(QaiTheme.rippleCard(this, QaiTheme.BG_CARD, QaiTheme.BORDER, 14));
        tile.setPadding(dp(14), dp(12), dp(14), dp(12));

        TextView head = new TextView(this);
        head.setText(spec.icon + "  " + spec.label);
        head.setTextColor(QaiTheme.TEXT_PRIMARY);
        head.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        head.setTypeface(Typeface.DEFAULT_BOLD);
        tile.addView(head);

        TextView sample = new TextView(this);
        sample.setText(spec.sampleCommand);
        sample.setTextColor(QaiTheme.TEXT_DIM);
        sample.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        sample.setPadding(0, dp(3), 0, 0);
        tile.addView(sample);

        tile.setOnClickListener(v -> {
            if ("generate_image".equals(spec.name)) {
                runImageGeneration("neon mountains under starry sky");
                switchTab(TAB_CHAT);
            } else {
                DeviceToolExecutor.ToolResult r = DeviceToolExecutor.tryDirectCommand(this, spec.sampleCommand);
                Toast.makeText(this, r.matched ? r.summary : "Tool ready: " + spec.sampleCommand, Toast.LENGTH_SHORT).show();
                refreshToolsTab();
            }
        });
        return tile;
    }

    private void refreshToolsTab() {
        if (toolsVitalsText == null) return;
        Intent bat = registerReceiver(null, new IntentFilter(Intent.ACTION_BATTERY_CHANGED));
        int pct = -1;
        if (bat != null) {
            int l = bat.getIntExtra(BatteryManager.EXTRA_LEVEL, -1);
            int s = bat.getIntExtra(BatteryManager.EXTRA_SCALE, 100);
            if (l >= 0 && s > 0) pct = Math.round(100f * l / s);
        }
        double avail = Qwen4Runtime.readAvailableRamGb();
        double total = Qwen4Runtime.readDeviceRamGb();
        String ip = OpenAiServer.getLocalIpAddress();
        toolsVitalsText.setText(String.format(Locale.US,
                "Device: %s\nBattery: %d%%   ·   RAM: %.1f / %.1f GB free\nLocal IP: %s   ·   Bridge: %s",
                DEVICE_FULL, pct, avail, total, ip,
                apiServer.isRunning() ? ("ON (:" + apiServer.getPort() + ")") : "OFF"));

        toolsLogContainer.removeAllViews();
        List<String> logs = DeviceToolExecutor.getRecentLogs();
        if (logs.isEmpty()) {
            TextView empty = new TextView(this);
            empty.setText("No tool calls executed yet. Tap any tool above or say a command.");
            empty.setTextColor(QaiTheme.TEXT_DIM);
            empty.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
            toolsLogContainer.addView(empty);
        } else {
            for (String line : logs) {
                TextView row = new TextView(this);
                row.setText("⚡ " + line);
                row.setTextColor(QaiTheme.TEXT_SECOND);
                row.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
                row.setPadding(0, dp(3), 0, dp(3));
                toolsLogContainer.addView(row);
            }
        }
    }

    /* ==================== TAB 4: STUDIO (MODEL / IMG / API / WEAR / EXPORT) ==================== */

    private View buildStudioPage() {
        ScrollView sv = new ScrollView(this);
        LinearLayout page = new LinearLayout(this);
        page.setOrientation(LinearLayout.VERTICAL);
        page.setPadding(dp(16), dp(14), dp(16), dp(28));

        /* 1. Qwen4-35B-A3B Engine Card */
        LinearLayout mCard = makeStudioCard(page, "Qwen4-35B-A3B Engine");
        studioModelStatus = makeCardText(mCard, "Checking model pack...");
        studioRamBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        studioRamBar.setMax(100);
        LinearLayout.LayoutParams rbLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
        rbLp.topMargin = dp(8);
        rbLp.bottomMargin = dp(10);
        mCard.addView(studioRamBar, rbLp);
        studioModelBtn = QaiTheme.primaryButton(this, "Load Qwen4-35B-A3B");
        studioModelBtn.setOnClickListener(v -> {
            if (runtime.isReady()) {
                runtime.stop();
                refreshAllState();
            } else {
                onLoadOrGrantClick();
            }
        });
        mCard.addView(studioModelBtn, matchWrap());

        /* 2. Image Generation Card (Explicit Selector + Download/Cancel) */
        LinearLayout iCard = makeStudioCard(page, "CPU Image Generation (stable-diffusion.cpp)");
        studioImgStatus = makeCardText(iCard, "Select a diffusion model:");
        LinearLayout selRow = new LinearLayout(this);
        selRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams srLp = matchWrap();
        srLp.topMargin = dp(8);
        srLp.bottomMargin = dp(8);

        btnSelSdxs = QaiTheme.secondaryButton(this, "SDXS-512 (683MB)", QaiTheme.BORDER, QaiTheme.TEXT_MUTED);
        btnSelSdxs.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        btnSelSdxs.setOnClickListener(v -> {
            if (downloadingModel) return;
            selectImageModel(ImageGenRuntime.MODEL_KEY_SDXS);
            refreshStudioTab();
        });
        LinearLayout.LayoutParams s1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        s1.rightMargin = dp(6);
        selRow.addView(btnSelSdxs, s1);

        btnSelTurbo = QaiTheme.secondaryButton(this, "SD-Turbo (1.8GB)", QaiTheme.BORDER, QaiTheme.TEXT_MUTED);
        btnSelTurbo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        btnSelTurbo.setOnClickListener(v -> {
            if (downloadingModel) return;
            selectImageModel(ImageGenRuntime.MODEL_KEY_SDTURBO);
            refreshStudioTab();
        });
        selRow.addView(btnSelTurbo, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        iCard.addView(selRow, srLp);

        studioDlBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        studioDlBar.setMax(100);
        studioDlBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams dLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
        dLp.bottomMargin = dp(8);
        iCard.addView(studioDlBar, dLp);

        studioDlBtn = QaiTheme.primaryButton(this, "Download Selected Model");
        studioDlBtn.setOnClickListener(v -> onDownloadImageModelClick());
        iCard.addView(studioDlBtn, matchWrap());

        /* 3. OpenAI API + Wear OS Bridge Card */
        LinearLayout aCard = makeStudioCard(page, "OpenAI API & Wear OS Watch Bridge");
        studioApiStatus = makeCardText(aCard, "Stopped · Broadcasts _qai._tcp. for Wear OS auto-discovery");
        LinearLayout aRow = new LinearLayout(this);
        aRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams arLp = matchWrap();
        arLp.topMargin = dp(8);
        arLp.bottomMargin = dp(8);

        studioPortInput = makeDarkInput(String.valueOf(savedApiPort), "Port");
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(dp(84), LinearLayout.LayoutParams.WRAP_CONTENT);
        pLp.rightMargin = dp(8);
        aRow.addView(studioPortInput, pLp);

        studioKeyInput = makeDarkInput(savedApiKey, "Optional API key (blank = open)");
        aRow.addView(studioKeyInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        aCard.addView(aRow, arLp);

        LinearLayout aBtns = new LinearLayout(this);
        aBtns.setOrientation(LinearLayout.HORIZONTAL);
        studioApiBtn = QaiTheme.primaryButton(this, "Start API & Wear Bridge");
        studioApiBtn.setOnClickListener(v -> toggleApiBridge());
        LinearLayout.LayoutParams ab1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        ab1.rightMargin = dp(6);
        aBtns.addView(studioApiBtn, ab1);

        Button btnCopyCurl = QaiTheme.secondaryButton(this, "Copy URL", QaiTheme.BORDER_STRONG, QaiTheme.TEXT_SECOND);
        btnCopyCurl.setOnClickListener(v -> {
            String url = "http://" + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort + "/v1";
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("QAI API", url));
            Toast.makeText(this, "Copied: " + url, Toast.LENGTH_SHORT).show();
        });
        aBtns.addView(btnCopyCurl);
        aCard.addView(aBtns, matchWrap());

        /* 4. Wear OS Watch Companion App Installer Card */
        LinearLayout wCard = makeStudioCard(page, "Wear OS Watch App Installer");
        TextView wDesc = makeCardText(wCard,
                "Install QAI-WearOS.apk straight onto your paired watch—bundled offline inside this app.");
        LinearLayout wRow1 = new LinearLayout(this);
        wRow1.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams wr1Lp = matchWrap();
        wr1Lp.topMargin = dp(8);
        wr1Lp.bottomMargin = dp(6);

        Button btnShareWatch = QaiTheme.primaryButton(this, "Install on Watch");
        btnShareWatch.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        btnShareWatch.setOnClickListener(v -> showWatchInstallGuide(wDesc));
        LinearLayout.LayoutParams wb1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        wb1.rightMargin = dp(6);
        wRow1.addView(btnShareWatch, wb1);

        Button btnSaveWatch = QaiTheme.secondaryButton(this, "Save APK", QaiTheme.BORDER_STRONG, QaiTheme.CYAN);
        btnSaveWatch.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        btnSaveWatch.setOnClickListener(v -> {
            try {
                File f = WearInstaller.saveToDownloads(this);
                wDesc.setText("✓ Saved to " + f.getAbsolutePath() + "\nUse Wear Installer 2, Bugjaeger, or ADB to push to watch.");
                wDesc.setTextColor(QaiTheme.GREEN);
                Toast.makeText(this, "Saved: " + f.getAbsolutePath(), Toast.LENGTH_LONG).show();
            } catch (Exception e) {
                Toast.makeText(this, "Save failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        });
        wRow1.addView(btnSaveWatch, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        wCard.addView(wRow1, wr1Lp);

        LinearLayout wRow2 = new LinearLayout(this);
        wRow2.setOrientation(LinearLayout.HORIZONTAL);
        Button btnWatchUrl = QaiTheme.secondaryButton(this, "Copy Watch URL", QaiTheme.BORDER_STRONG, QaiTheme.TEXT_SECOND);
        btnWatchUrl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        btnWatchUrl.setOnClickListener(v -> {
            if (!apiServer.isRunning()) toggleApiBridge();
            String url = "http://" + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort + "/wear/QAI-WearOS.apk";
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("QAI Watch APK URL", url));
            wDesc.setText("Direct watch download URL:\n" + url);
            wDesc.setTextColor(QaiTheme.CYAN);
            Toast.makeText(this, "Copied watch URL!", Toast.LENGTH_SHORT).show();
        });
        LinearLayout.LayoutParams wb2 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        wb2.rightMargin = dp(6);
        wRow2.addView(btnWatchUrl, wb2);

        Button btnWatchAdb = QaiTheme.secondaryButton(this, "Copy ADB Cmd", QaiTheme.BORDER_STRONG, QaiTheme.TEXT_SECOND);
        btnWatchAdb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        btnWatchAdb.setOnClickListener(v -> {
            try { WearInstaller.saveToDownloads(this); } catch (Exception ignored) {}
            String cmd = "adb install -r " + WearInstaller.PUBLIC_DOWNLOAD_PATH;
            ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
            if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("QAI Watch ADB", cmd));
            Toast.makeText(this, "Copied: " + cmd, Toast.LENGTH_LONG).show();
        });
        wRow2.addView(btnWatchAdb, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        wCard.addView(wRow2, matchWrap());

        /* 5. Exports & Auto-Save Locations Card */
        LinearLayout eCard = makeStudioCard(page, "Save Locations & Chat Export");
        studioPathsText = makeCardText(eCard, "");
        studioImgDirIn = makeDarkInput(imageSaveDir, "Auto-save folder for images");
        LinearLayout.LayoutParams idLp = matchWrap();
        idLp.topMargin = dp(8);
        idLp.bottomMargin = dp(6);
        eCard.addView(studioImgDirIn, idLp);

        studioExpDirIn = makeDarkInput(exportSaveDir, "Chat export folder (.md / .pdf)");
        LinearLayout.LayoutParams edLp = matchWrap();
        edLp.bottomMargin = dp(8);
        eCard.addView(studioExpDirIn, edLp);

        Button btnSavePaths = QaiTheme.secondaryButton(this, "Save Folders", QaiTheme.BORDER_STRONG, QaiTheme.CYAN);
        btnSavePaths.setOnClickListener(v -> saveFolderSettings());
        eCard.addView(btnSavePaths, matchWrap());

        LinearLayout exRow = new LinearLayout(this);
        exRow.setOrientation(LinearLayout.HORIZONTAL);
        LinearLayout.LayoutParams exLp = matchWrap();
        exLp.topMargin = dp(8);
        Button btnMd = QaiTheme.secondaryButton(this, "Export .md", QaiTheme.BORDER_STRONG, QaiTheme.TEXT_PRIMARY);
        btnMd.setOnClickListener(v -> exportCurrentChat(false));
        LinearLayout.LayoutParams ex1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        ex1.rightMargin = dp(6);
        exRow.addView(btnMd, ex1);
        Button btnPdf = QaiTheme.secondaryButton(this, "Export .pdf", QaiTheme.BLUE, QaiTheme.TEXT_PRIMARY);
        btnPdf.setOnClickListener(v -> exportCurrentChat(true));
        exRow.addView(btnPdf, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        eCard.addView(exRow, exLp);

        /* 5. Default Digital Assistant Card */
        LinearLayout dCard = makeStudioCard(page, "System Voice Assistant");
        makeCardText(dCard, "Use " + APP_BRAND + " as your default Android assistant over Gemini.");
        Button btnDef = QaiTheme.secondaryButton(this, "Open Default Assistant Settings", QaiTheme.BORDER_STRONG, QaiTheme.CYAN);
        LinearLayout.LayoutParams dfLp = matchWrap();
        dfLp.topMargin = dp(8);
        btnDef.setOnClickListener(v -> openDefaultAssistantSettings());
        dCard.addView(btnDef, dfLp);

        sv.addView(page);
        return sv;
    }

    private LinearLayout makeStudioCard(LinearLayout parent, String titleText) {
        LinearLayout card = new LinearLayout(this);
        card.setOrientation(LinearLayout.VERTICAL);
        card.setBackground(QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.BORDER, 16));
        card.setPadding(dp(16), dp(14), dp(16), dp(14));
        LinearLayout.LayoutParams lp = matchWrap();
        lp.bottomMargin = dp(12);

        TextView t = new TextView(this);
        t.setText(titleText);
        t.setTextColor(QaiTheme.TEXT_PRIMARY);
        t.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        t.setTypeface(Typeface.DEFAULT_BOLD);
        t.setPadding(0, 0, 0, dp(4));
        card.addView(t);

        parent.addView(card, lp);
        return card;
    }

    private TextView makeCardText(LinearLayout card, String text) {
        TextView tv = new TextView(this);
        tv.setText(text);
        tv.setTextColor(QaiTheme.TEXT_MUTED);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        tv.setLineSpacing(dp(2), 1f);
        card.addView(tv);
        return tv;
    }

    private EditText makeDarkInput(String value, String hint) {
        EditText et = new EditText(this);
        et.setText(value);
        et.setHint(hint);
        et.setHintTextColor(QaiTheme.TEXT_DIM);
        et.setTextColor(QaiTheme.TEXT_PRIMARY);
        et.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        et.setBackground(QaiTheme.card(this, QaiTheme.BG_ABYSS, QaiTheme.BORDER, 10));
        et.setPadding(dp(12), dp(8), dp(12), dp(8));
        return et;
    }

    /* ==================== STATE REFRESH ==================== */

    private void refreshAllState() {
        boolean permOk = hasAllFilesAccess();
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);

        if (runtime.isReady()) {
            headerStatusBadge.setText("● Ready");
            headerStatusBadge.setTextColor(QaiTheme.GREEN);
            headerStatusBadge.setBackground(QaiTheme.card(this, QaiTheme.GREEN_BG, QaiTheme.GREEN, 20));
            heroStatus.setText("Qwen4-35B-A3B loaded · " + runtime.getHotExperts() + "/256 hot experts");
            heroStatus.setTextColor(QaiTheme.GREEN);
            btnHeroAction.setVisibility(View.GONE);
            heroProgress.setVisibility(View.GONE);
        } else if (loadingModel) {
            headerStatusBadge.setText("● Loading");
            headerStatusBadge.setTextColor(QaiTheme.AMBER);
            headerStatusBadge.setBackground(QaiTheme.card(this, QaiTheme.AMBER_BG, QaiTheme.AMBER, 20));
            btnHeroAction.setEnabled(false);
            heroProgress.setVisibility(View.VISIBLE);
        } else if (!permOk) {
            headerStatusBadge.setText("● Storage");
            headerStatusBadge.setTextColor(QaiTheme.AMBER);
            headerStatusBadge.setBackground(QaiTheme.card(this, QaiTheme.AMBER_BG, QaiTheme.AMBER, 20));
            heroStatus.setText("Grant All Files Access to load your 24 GB Qwen4 pack.");
            btnHeroAction.setVisibility(View.VISIBLE);
            btnHeroAction.setEnabled(true);
            btnHeroAction.setText("Grant Storage Access");
        } else if (!st.ready) {
            headerStatusBadge.setText("● Pack Missing");
            headerStatusBadge.setTextColor(QaiTheme.RED);
            headerStatusBadge.setBackground(QaiTheme.card(this, QaiTheme.RED_BG, QaiTheme.RED, 20));
            heroStatus.setText(String.format(Locale.US, "Found %d/%d files in %s", st.foundCount, st.totalCount, st.dir.getAbsolutePath()));
            btnHeroAction.setVisibility(View.VISIBLE);
            btnHeroAction.setEnabled(true);
            btnHeroAction.setText("Open Studio");
        } else {
            double avail = Qwen4Runtime.readAvailableRamGb();
            int hot = Qwen4Runtime.computeHotExperts(avail);
            headerStatusBadge.setText("● Ready to Load");
            headerStatusBadge.setTextColor(QaiTheme.CYAN);
            headerStatusBadge.setBackground(QaiTheme.card(this, 0xFF0E2233, QaiTheme.CYAN, 20));
            heroStatus.setText(String.format(Locale.US, "✓ %d/%d files ready (%.1f GB) · %d/256 hot experts",
                    st.foundCount, st.totalCount, st.totalBytes / 1e9, hot));
            btnHeroAction.setVisibility(View.VISIBLE);
            btnHeroAction.setEnabled(true);
            btnHeroAction.setText("Load Qwen4-35B-A3B");
        }

        refreshStudioTab();
        refreshVoiceTab();
    }

    private void refreshStudioTab() {
        if (studioModelStatus == null) return;
        double avail = Qwen4Runtime.readAvailableRamGb();
        double total = Qwen4Runtime.readDeviceRamGb();
        int hot = Qwen4Runtime.computeHotExperts(avail);
        int usedPct = (int) Math.max(0, Math.min(100, Math.round(100.0 * (total - avail) / total)));
        studioRamBar.setProgress(usedPct);

        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        studioModelStatus.setText(String.format(Locale.US,
                "Pack: %d/%d files (%.1f GB)\nRAM: %.1f GB free / %.1f GB total → %d/256 hot experts\nStatus: %s",
                st.foundCount, st.totalCount, st.totalBytes / 1e9, avail, total, hot,
                runtime.isReady() ? "Loaded & Running ✓" : (loadingModel ? "Loading..." : "Unloaded")));
        studioModelBtn.setText(runtime.isReady() ? "Unload Qwen4-35B-A3B" : (hasAllFilesAccess() ? "Load Qwen4-35B-A3B" : "Grant Storage Access"));

        /* Image model selector state */
        boolean isSdxs = ImageGenRuntime.MODEL_KEY_SDXS.equals(selectedImageModelKey);
        btnSelSdxs.setText((isSdxs ? "● " : "○ ") + "SDXS-512 (683MB)");
        btnSelSdxs.setBackground(QaiTheme.rippleCard(this, isSdxs ? QaiTheme.BLUE_DEEP : QaiTheme.BG_CARD_ALT,
                isSdxs ? QaiTheme.BLUE : QaiTheme.BORDER, 10));
        btnSelSdxs.setTextColor(isSdxs ? Color.WHITE : QaiTheme.TEXT_MUTED);

        btnSelTurbo.setText((!isSdxs ? "● " : "○ ") + "SD-Turbo (1.8GB)");
        btnSelTurbo.setBackground(QaiTheme.rippleCard(this, !isSdxs ? QaiTheme.BLUE_DEEP : QaiTheme.BG_CARD_ALT,
                !isSdxs ? QaiTheme.BLUE : QaiTheme.BORDER, 10));
        btnSelTurbo.setTextColor(!isSdxs ? Color.WHITE : QaiTheme.TEXT_MUTED);

        File exact = ImageGenRuntime.findModelByKey(selectedImageModelKey,
                ImageGenRuntime.DEFAULT_MODELS_DIR, ImageGenRuntime.ALT_MODELS_DIR, "/sdcard/Download");
        if (downloadingModel) {
            studioDlBtn.setText("Cancel Download");
            studioDlBar.setVisibility(View.VISIBLE);
        } else if (exact != null) {
            int steps = ImageGenRuntime.defaultStepsFor(exact);
            studioImgStatus.setText(String.format(Locale.US, "✓ Installed: %s (%.0f MB · %d step%s)",
                    exact.getName(), exact.length() / 1e6, steps, steps > 1 ? "s" : ""));
            studioImgStatus.setTextColor(QaiTheme.GREEN);
            studioDlBtn.setText("✓ Ready (" + (isSdxs ? "SDXS-512" : "SD-Turbo") + ")");
            studioDlBar.setVisibility(View.GONE);
        } else {
            studioImgStatus.setText("Selected: " + ImageGenRuntime.displayNameForKey(selectedImageModelKey) + " · Not downloaded");
            studioImgStatus.setTextColor(QaiTheme.AMBER);
            studioDlBtn.setText("Download " + (isSdxs ? "SDXS-512 (683 MB)" : "SD-Turbo (1.85 GB)"));
            studioDlBar.setVisibility(View.GONE);
        }

        if (apiServer.isRunning()) {
            studioApiStatus.setText(String.format(Locale.US,
                    "● Active at http://%s:%d/v1\nWear OS auto-discovery (_qai._tcp.) ON · Auth: %s",
                    OpenAiServer.getLocalIpAddress(), apiServer.getPort(),
                    apiServer.isAuthEnabled() ? "Bearer Key" : "Open"));
            studioApiStatus.setTextColor(QaiTheme.GREEN);
            studioApiBtn.setText("Stop Bridge & API");
        } else {
            studioApiStatus.setText("Stopped · Start to enable OpenAI API & Wear OS watch queries");
            studioApiStatus.setTextColor(QaiTheme.TEXT_MUTED);
            studioApiBtn.setText("Start API & Wear Bridge");
        }

        studioPathsText.setText("Current chat messages: " + chatHistory.size());
    }

    /* ==================== ACTIONS ==================== */

    private void onLoadOrGrantClick() {
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) {
            switchTab(TAB_STUDIO);
            return;
        }
        startQwen4Engine();
    }

    private void startQwen4Engine() {
        if (loadingModel || runtime.isReady()) return;
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) return;

        loadingModel = true;
        refreshAllState();
        executor.execute(() -> {
            try {
                runtime.start(getApplicationContext(), st.dir, msg -> runOnUiThread(() -> {
                    heroStatus.setText(msg);
                    if (studioModelStatus != null) studioModelStatus.setText(msg);
                }));
                runOnUiThread(() -> {
                    loadingModel = false;
                    refreshAllState();
                    Toast.makeText(this, "Qwen4-35B-A3B Ready", Toast.LENGTH_SHORT).show();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    loadingModel = false;
                    refreshAllState();
                    heroStatus.setText("Error: " + e.getMessage());
                    heroStatus.setTextColor(QaiTheme.RED);
                });
            }
        });
    }

    private void selectImageModel(String key) {
        selectedImageModelKey = ImageGenRuntime.MODEL_KEY_SDTURBO.equals(key)
                ? ImageGenRuntime.MODEL_KEY_SDTURBO : ImageGenRuntime.MODEL_KEY_SDXS;
        imageRuntime.setSelectedModelKey(selectedImageModelKey);
        getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                .putString("selected_image_model", selectedImageModelKey).apply();
    }

    private void onDownloadImageModelClick() {
        if (downloadingModel) {
            downloadCancelFlag.set(true);
            return;
        }
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        File already = ImageGenRuntime.findModelByKey(selectedImageModelKey,
                ImageGenRuntime.DEFAULT_MODELS_DIR, ImageGenRuntime.ALT_MODELS_DIR, "/sdcard/Download");
        if (already != null) {
            Toast.makeText(this, already.getName() + " is already installed!", Toast.LENGTH_SHORT).show();
            return;
        }
        String url = ImageGenRuntime.urlForKey(selectedImageModelKey);
        String fname = ImageGenRuntime.filenameForKey(selectedImageModelKey);
        downloadingModel = true;
        downloadCancelFlag.set(false);
        studioDlBar.setProgress(0);
        refreshStudioTab();

        imageExecutor.execute(() -> ImageGenRuntime.downloadModel(
                url, fname, ImageGenRuntime.DEFAULT_MODELS_DIR, downloadCancelFlag,
                new ImageGenRuntime.DownloadListener() {
                    @Override public void onProgress(long dl, long tot) {
                        runOnUiThread(() -> {
                            if (tot > 0) {
                                int pct = (int) ((100L * dl) / tot);
                                studioDlBar.setProgress(pct);
                                studioImgStatus.setText(String.format(Locale.US, "Downloading %s: %.1f/%.1f MB (%d%%)",
                                        fname, dl / 1e6, tot / 1e6, pct));
                            }
                        });
                    }
                    @Override public void onComplete(File f) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            refreshStudioTab();
                            Toast.makeText(MainActivity.this, "Downloaded " + f.getName(), Toast.LENGTH_SHORT).show();
                        });
                    }
                    @Override public void onError(String m) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            refreshStudioTab();
                            studioImgStatus.setText("✗ " + m);
                            studioImgStatus.setTextColor(QaiTheme.RED);
                        });
                    }
                }));
    }

    private void toggleApiBridge() {
        if (apiServer.isRunning()) {
            apiServer.stop();
            stopService(new Intent(this, QaiForegroundService.class).setAction(QaiForegroundService.ACTION_STOP));
            refreshAllState();
            return;
        }
        try {
            savedApiPort = Integer.parseInt(studioPortInput.getText().toString().trim());
        } catch (Exception ignored) { savedApiPort = 8080; }
        savedApiKey = studioKeyInput.getText().toString().trim();
        getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                .putInt("api_port", savedApiPort).putString("api_key", savedApiKey).apply();
        try {
            apiServer.start(savedApiPort, savedApiKey);
            Intent fg = new Intent(this, QaiForegroundService.class)
                    .setAction(QaiForegroundService.ACTION_START)
                    .putExtra(QaiForegroundService.EXTRA_PORT, savedApiPort)
                    .putExtra(QaiForegroundService.EXTRA_DEVICE, DEVICE_FULL);
            if (Build.VERSION.SDK_INT >= 26) startForegroundService(fg);
            else startService(fg);
            refreshAllState();
            Toast.makeText(this, "API & Wear OS Bridge live on :" + savedApiPort, Toast.LENGTH_SHORT).show();
        } catch (Exception e) {
            Toast.makeText(this, "Failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
        }
    }

    private void saveFolderSettings() {
        String newImg = studioImgDirIn.getText().toString().trim();
        String newExp = studioExpDirIn.getText().toString().trim();
        if (!newImg.isEmpty()) imageSaveDir = newImg;
        if (!newExp.isEmpty()) exportSaveDir = newExp;
        imageRuntime.setOutputDirPath(imageSaveDir);
        getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                .putString("image_save_dir", imageSaveDir)
                .putString("export_save_dir", exportSaveDir).apply();
        Toast.makeText(this, "Folders saved!", Toast.LENGTH_SHORT).show();
    }

    private void exportCurrentChat(boolean asPdf) {
        if (chatHistory.isEmpty()) {
            Toast.makeText(this, "No messages to export yet.", Toast.LENGTH_SHORT).show();
            return;
        }
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        final List<ChatExporter.ChatTurn> snap = new ArrayList<>(chatHistory);
        imageExecutor.execute(() -> {
            try {
                File outDir = new File(exportSaveDir);
                File f = asPdf
                        ? ChatExporter.exportPdf(snap, APP_BRAND, DEVICE_FULL, outDir)
                        : ChatExporter.exportMarkdown(snap, APP_BRAND, DEVICE_FULL, outDir);
                MediaScannerConnection.scanFile(getApplicationContext(),
                        new String[] { f.getAbsolutePath() }, null, null);
                runOnUiThread(() -> Toast.makeText(this, "Exported: " + f.getName(), Toast.LENGTH_LONG).show());
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(this, "Export failed: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    /* ==================== VOICE STT ==================== */

    private void toggleVoiceInput() {
        if (listening) stopListening();
        else startListening();
    }

    private void startListening() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingVoiceAssist = true;
            requestPermissions(new String[] { Manifest.permission.RECORD_AUDIO }, REQ_AUDIO_PERM);
            return;
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Toast.makeText(this, "Speech recognition not available", Toast.LENGTH_SHORT).show();
            return;
        }
        stopSpeaking();
        if (speechRecognizer == null) {
            speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this);
            speechRecognizer.setRecognitionListener(new RecognitionListener() {
                @Override public void onReadyForSpeech(Bundle b) { setListeningUi(true); }
                @Override public void onBeginningOfSpeech() {}
                @Override public void onRmsChanged(float rms) { if (voiceOrb != null) voiceOrb.setRmsLevel(rms); }
                @Override public void onBufferReceived(byte[] b) {}
                @Override public void onEndOfSpeech() { setListeningUi(false); }
                @Override public void onError(int err) { setListeningUi(false); }
                @Override public void onEvent(int t, Bundle b) {}
                @Override public void onPartialResults(Bundle partial) {
                    ArrayList<String> list = partial.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty()) {
                        String s = list.get(0);
                        if (activeTab == TAB_VOICE) voiceTranscript.setText(s);
                        else { promptInput.setText(s); promptInput.setSelection(s.length()); }
                    }
                }
                @Override public void onResults(Bundle results) {
                    setListeningUi(false);
                    ArrayList<String> list = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty() && !list.get(0).trim().isEmpty()) {
                        handleUserInput(list.get(0).trim());
                    }
                }
            });
        }
        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        intent.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault());
        setListeningUi(true);
        speechRecognizer.startListening(intent);
    }

    private void stopListening() {
        if (speechRecognizer != null) speechRecognizer.stopListening();
        setListeningUi(false);
    }

    private void setListeningUi(boolean active) {
        listening = active;
        runOnUiThread(() -> {
            btnMic.setText(active ? "■" : "🎙");
            btnMic.setBackground(QaiTheme.rippleCard(this,
                    active ? QaiTheme.RED : QaiTheme.BG_CARD_ALT,
                    active ? QaiTheme.RED : QaiTheme.BORDER, 20));
            if (voiceOrb != null) voiceOrb.setState(active ? QaiOrbView.STATE_LISTENING : QaiOrbView.STATE_IDLE);
            if (voiceStateLabel != null) voiceStateLabel.setText(active ? "Listening..." : "Tap orb to speak");
            if (btnVoiceOrbAction != null) btnVoiceOrbAction.setText(active ? "Stop Listening" : "Start Listening");
        });
    }

    /* ==================== CHAT + TOOL CALLING ==================== */

    private void onSendClicked() {
        if (generating) {
            runtime.cancelCurrent();
            stopSpeaking();
            return;
        }
        String text = promptInput.getText().toString().trim();
        if (text.isEmpty() && pendingImageFile == null) return;
        if (text.isEmpty() && pendingImageFile != null) text = "Describe this image clearly.";
        promptInput.setText("");
        handleUserInput(text);
    }

    private void openImagePicker() {
        Intent pick = new Intent(Intent.ACTION_OPEN_DOCUMENT);
        pick.addCategory(Intent.CATEGORY_OPENABLE);
        pick.setType("image/*");
        startActivityForResult(pick, REQ_PICK_IMAGE);
    }

    private void clearAttachedImage() {
        pendingImageFile = null;
        if (attachPreviewBar != null) attachPreviewBar.setVisibility(View.GONE);
    }

    @Override
    protected void onActivityResult(int requestCode, int resultCode, Intent data) {
        super.onActivityResult(requestCode, resultCode, data);
        if (requestCode == REQ_PICK_IMAGE && resultCode == RESULT_OK && data != null && data.getData() != null) {
            Uri uri = data.getData();
            try {
                File tmpDir = new File(getCacheDir(), "qai_vision_pick");
                if (!tmpDir.exists()) tmpDir.mkdirs();
                File rawFile = new File(tmpDir, "pick_" + System.currentTimeMillis() + ".img");
                try (InputStream in = getContentResolver().openInputStream(uri);
                     FileOutputStream out = new FileOutputStream(rawFile)) {
                    byte[] buf = new byte[65536];
                    int n;
                    while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
                }
                File prepared = Qwen4VisionRuntime.prepareImageFile(this, rawFile);
                rawFile.delete();
                pendingImageFile = prepared;
                Bitmap thumb = BitmapFactory.decodeFile(prepared.getAbsolutePath());
                if (thumb != null) attachThumb.setImageBitmap(thumb);
                attachLabel.setText("Photo ready · Ask a question about it");
                attachPreviewBar.setVisibility(View.VISIBLE);
                switchTab(TAB_CHAT);
            } catch (Exception e) {
                Toast.makeText(this, "Could not load image: " + e.getMessage(), Toast.LENGTH_LONG).show();
            }
        }
    }

    private void handleUserInput(String text) {
        stopSpeaking();
        if (text.startsWith("/imagine ") || text.startsWith("/img ")) {
            String p = text.substring(text.indexOf(' ') + 1).trim();
            if (!p.isEmpty()) {
                switchTab(TAB_CHAT);
                runImageGeneration(p);
            }
            return;
        }

        /* 1. Try instant on-device tool call (works immediately even if Qwen4 isn't loaded!) */
        DeviceToolExecutor.ToolResult direct = DeviceToolExecutor.tryDirectCommand(this, text);
        if (direct.matched) {
            emptyHero.setVisibility(View.GONE);
            addBubble(text, true);
            chatHistory.add(new ChatExporter.ChatTurn("You", text, null, null));
            addToolChip(direct);
            BubbleViews replyBv = addBubble(direct.summary, false);
            replyBv.meta.setText("⚡ Instant Device Tool · " + direct.toolName);
            chatHistory.add(new ChatExporter.ChatTurn("Assistant", direct.summary, null, "Tool: " + direct.toolName));
            if (activeTab == TAB_VOICE) voiceTranscript.setText(direct.summary);
            speakText(direct.summary);
            return;
        }

        if (!runtime.isReady()) {
            Toast.makeText(this, "Load Qwen4-35B-A3B in Studio or tap Load first", Toast.LENGTH_SHORT).show();
            onLoadOrGrantClick();
            return;
        }

        final File attachedPhoto = pendingImageFile;
        clearAttachedImage();

        emptyHero.setVisibility(View.GONE);
        generating = true;
        btnSend.setText("■");
        btnSend.setBackground(QaiTheme.rippleCard(this, QaiTheme.RED, QaiTheme.RED, 20));
        if (voiceOrb != null) voiceOrb.setState(QaiOrbView.STATE_THINKING);
        if (voiceStateLabel != null) voiceStateLabel.setText(attachedPhoto != null ? "Analyzing photo..." : "Thinking...");

        BubbleViews userBv = addBubble(text, true);
        if (attachedPhoto != null) {
            Bitmap ubmp = BitmapFactory.decodeFile(attachedPhoto.getAbsolutePath());
            if (ubmp != null) {
                ImageView uiv = new ImageView(this);
                uiv.setImageBitmap(ubmp);
                uiv.setAdjustViewBounds(true);
                uiv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                LinearLayout.LayoutParams uLp = new LinearLayout.LayoutParams(dp(210), dp(210));
                uLp.topMargin = dp(6);
                userBv.bubble.addView(uiv, 0, uLp);
            }
        }
        chatHistory.add(new ChatExporter.ChatTurn("You", text,
                attachedPhoto != null ? attachedPhoto.getAbsolutePath() : null, null));
        final BubbleViews ab = addBubble(attachedPhoto != null ? "Encoding image with Qwen4 Vision..." : "Thinking...", false);

        executor.execute(() -> {
            List<Qwen4VisionRuntime.ImageEmbedding> imgEmbeds = new ArrayList<>();
            if (attachedPhoto != null) {
                try {
                    File packDir = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).dir;
                    Qwen4VisionRuntime.ImageEmbedding emb = Qwen4VisionRuntime.encodeImage(
                            getApplicationContext(), packDir, attachedPhoto, Qwen4VisionRuntime.DEFAULT_MAX_TOKENS);
                    imgEmbeds.add(emb);
                    runOnUiThread(() -> ab.meta.setText(String.format(Locale.US,
                            "Vision encoded (%dx%d = %d tokens) in %.1fs...",
                            emb.nx, emb.ny, emb.tokenCount(), emb.encodeSec)));
                } catch (Exception e) {
                    runOnUiThread(() -> {
                        ab.body.setText("Vision Error: " + e.getMessage());
                        ab.body.setTextColor(QaiTheme.RED);
                        finishGenUi();
                    });
                    return;
                }
            }

            Qwen4Tokenizer tok = runtime.getTokenizer();
            /* When an image is attached, build a fresh turn prompt so exact token positions match `I <start>` */
            List<Integer> reqTokens = !imgEmbeds.isEmpty() ? new ArrayList<>() : conversationTokens;
            if (!hasSystemPrompt || !imgEmbeds.isEmpty()) {
                for (int id : Qwen4Tokenizer.ROLE_SYSTEM) reqTokens.add(id);
                reqTokens.addAll(tok.encode(
                        "You are " + APP_BRAND + ", a sleek, concise local AI assistant on a " + DEVICE_FULL + ".\n"
                        + DeviceToolExecutor.SYSTEM_TOOLS_PROMPT));
                reqTokens.add(Qwen4Tokenizer.IM_END);
                reqTokens.add(Qwen4Tokenizer.NL);
                if (imgEmbeds.isEmpty()) hasSystemPrompt = true;
            }
            for (int id : Qwen4Tokenizer.ROLE_USER) reqTokens.add(id);
            for (Qwen4VisionRuntime.ImageEmbedding emb : imgEmbeds) {
                Qwen4VisionRuntime.appendImageTokens(reqTokens, emb);
            }
            reqTokens.addAll(tok.encode(text));
            reqTokens.add(Qwen4Tokenizer.IM_END);
            reqTokens.add(Qwen4Tokenizer.NL);
            for (int id : Qwen4Tokenizer.ROLE_ASSIST) reqTokens.add(id);

            runtime.generateWithImages(new ArrayList<>(reqTokens), imgEmbeds, 512, new Qwen4Runtime.StreamListener() {
                @Override public void onPrefill(int p, int r, double s) {
                    runOnUiThread(() -> ab.meta.setText(String.format(Locale.US, "Prefill %.1fs...", s)));
                }
                @Override public void onTextUpdate(String t) {
                    runOnUiThread(() -> {
                        ab.body.setText(t);
                        if (activeTab == TAB_VOICE) voiceTranscript.setText(t);
                        scrollToBottom();
                    });
                }
                @Override public void onDone(String t, List<Integer> ids, Qwen4Runtime.GenStats st) {
                    conversationTokens.addAll(ids);
                    conversationTokens.add(Qwen4Tokenizer.IM_END);
                    conversationTokens.add(Qwen4Tokenizer.NL);

                    final boolean wasCancelled = runtime.wasCancelled();
                    final DeviceToolExecutor.ToolResult tr = !wasCancelled
                            ? DeviceToolExecutor.tryExecuteModelToolCall(MainActivity.this, t)
                            : DeviceToolExecutor.ToolResult.none();
                    final String reply = tr.matched ? tr.summary : (t.isEmpty() ? "(empty response)" : t);
                    final String meta = String.format(Locale.US, "%.1f tok/s · %d tok%s",
                            st.tokPerSec(), st.generatedTokens, wasCancelled ? " (stopped)" : "");
                    chatHistory.add(new ChatExporter.ChatTurn("Assistant", reply, null, meta));

                    runOnUiThread(() -> {
                        if (tr.matched) addToolChip(tr);
                        ab.body.setText(reply);
                        ab.meta.setText(meta);
                        if (activeTab == TAB_VOICE) voiceTranscript.setText(reply);
                        finishGenUi();
                        if (tr.imagePrompt != null) runImageGeneration(tr.imagePrompt);
                        else if (!wasCancelled) speakText(reply);
                    });
                }
                @Override public void onError(String m) {
                    runOnUiThread(() -> {
                        ab.body.setText("Error: " + m);
                        ab.body.setTextColor(QaiTheme.RED);
                        finishGenUi();
                    });
                }
            });
        });
    }

    private void runImageGeneration(String prompt) {
        File model = ImageGenRuntime.findInstalledModel(selectedImageModelKey);
        if (model == null) {
            switchTab(TAB_STUDIO);
            Toast.makeText(this, "Download SDXS-512 or SD-Turbo first", Toast.LENGTH_SHORT).show();
            return;
        }
        emptyHero.setVisibility(View.GONE);
        addBubble("/imagine " + prompt, true);
        chatHistory.add(new ChatExporter.ChatTurn("You", "/imagine " + prompt, null, null));
        final BubbleViews sb = addBubble("Generating 512×512 image...", false);
        sb.meta.setText(model.getName());

        imageExecutor.execute(() -> imageRuntime.generate(
                getApplicationContext(), model, prompt, 512, 512, 0, new ImageGenRuntime.GenListener() {
                    @Override public void onProgress(String line) {
                        runOnUiThread(() -> sb.meta.setText(line));
                    }
                    @Override public void onComplete(File f, double elapsed, int steps, int w, int h) {
                        Bitmap bmp = BitmapFactory.decodeFile(f.getAbsolutePath());
                        final String meta = String.format(Locale.US, "%d×%d · %d step%s · %.1fs · %s",
                                w, h, steps, steps > 1 ? "s" : "", elapsed, f.getParent());
                        chatHistory.add(new ChatExporter.ChatTurn("Assistant", prompt, f.getAbsolutePath(), meta));
                        runOnUiThread(() -> {
                            sb.body.setText(prompt);
                            if (bmp != null) {
                                ImageView iv = new ImageView(MainActivity.this);
                                iv.setImageBitmap(bmp);
                                iv.setAdjustViewBounds(true);
                                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                                LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(dp(264), dp(264));
                                ivLp.topMargin = dp(8);
                                sb.bubble.addView(iv, 1, ivLp);

                                LinearLayout acts = new LinearLayout(MainActivity.this);
                                acts.setPadding(0, dp(8), 0, dp(2));
                                Button dl = QaiTheme.secondaryButton(MainActivity.this, "⬇ Save Copy",
                                        QaiTheme.BLUE, QaiTheme.TEXT_PRIMARY);
                                dl.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                                dl.setOnClickListener(v -> imageExecutor.execute(() -> {
                                    try {
                                        File dst = ChatExporter.copyFileToDir(f, new File("/sdcard/Download"));
                                        MediaScannerConnection.scanFile(getApplicationContext(),
                                                new String[] { dst.getAbsolutePath() }, null, null);
                                        runOnUiThread(() -> Toast.makeText(MainActivity.this,
                                                "Saved: " + dst.getAbsolutePath(), Toast.LENGTH_LONG).show());
                                    } catch (Exception ex) {
                                        runOnUiThread(() -> Toast.makeText(MainActivity.this,
                                                "Save failed: " + ex.getMessage(), Toast.LENGTH_LONG).show());
                                    }
                                }));
                                LinearLayout.LayoutParams dlLp = new LinearLayout.LayoutParams(
                                        LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                                dlLp.rightMargin = dp(6);
                                acts.addView(dl, dlLp);

                                Button fld = QaiTheme.secondaryButton(MainActivity.this, "📁 Folder",
                                        QaiTheme.BORDER, QaiTheme.TEXT_MUTED);
                                fld.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                                fld.setOnClickListener(v -> switchTab(TAB_STUDIO));
                                acts.addView(fld);
                                sb.bubble.addView(acts, 2);
                            }
                            sb.meta.setText(meta);
                            scrollToBottom();
                        });
                    }
                    @Override public void onError(String m) {
                        runOnUiThread(() -> {
                            sb.body.setText("Image Error: " + m);
                            sb.body.setTextColor(QaiTheme.RED);
                        });
                    }
                }));
    }

    private void addToolChip(DeviceToolExecutor.ToolResult r) {
        TextView chip = QaiTheme.badge(this, "⚡ " + r.toolName + " → " + (r.ok ? "OK" : "Error"),
                r.ok ? QaiTheme.GREEN : QaiTheme.RED,
                r.ok ? QaiTheme.GREEN_BG : QaiTheme.RED_BG,
                r.ok ? QaiTheme.GREEN : QaiTheme.RED);
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(6);
        chatContainer.addView(chip, lp);
    }

    private void finishGenUi() {
        generating = false;
        btnSend.setText("↑");
        btnSend.setBackground(QaiTheme.rippleGradient(this, QaiTheme.BLUE, QaiTheme.CYAN, 20));
        if (voiceOrb != null && !listening) voiceOrb.setState(QaiOrbView.STATE_IDLE);
        if (voiceStateLabel != null && !listening) voiceStateLabel.setText("Tap orb to speak");
        scrollToBottom();
    }

    private void resetConversation() {
        if (generating) return;
        stopSpeaking();
        conversationTokens.clear();
        chatHistory.clear();
        hasSystemPrompt = false;
        chatContainer.removeAllViews();
        chatContainer.addView(emptyHero);
        emptyHero.setVisibility(View.VISIBLE);
        switchTab(TAB_CHAT);
        refreshAllState();
    }

    private static class BubbleViews {
        LinearLayout bubble;
        TextView body;
        TextView meta;
    }

    private BubbleViews addBubble(String text, boolean isUser) {
        LinearLayout row = new LinearLayout(this);
        row.setGravity(isUser ? Gravity.END : Gravity.START);
        LinearLayout.LayoutParams rLp = matchWrap();
        rLp.bottomMargin = dp(12);

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(isUser
                ? QaiTheme.gradientBox(this, QaiTheme.BLUE_DEEP, QaiTheme.BLUE, 18, QaiTheme.BLUE)
                : QaiTheme.card(this, QaiTheme.BG_CARD, QaiTheme.BORDER, 18));
        bubble.setPadding(dp(14), dp(10), dp(14), dp(10));

        TextView body = new TextView(this);
        body.setText(text);
        body.setTextColor(isUser ? Color.WHITE : QaiTheme.TEXT_PRIMARY);
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        body.setLineSpacing(dp(3), 1f);
        body.setTextIsSelectable(true);
        body.setMaxWidth((int) (getResources().getDisplayMetrics().widthPixels * 0.82f));
        bubble.addView(body);

        TextView meta = new TextView(this);
        meta.setTextColor(QaiTheme.TEXT_DIM);
        meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        meta.setPadding(0, dp(4), 0, 0);
        if (!isUser) bubble.addView(meta);

        row.addView(bubble);
        row.setAlpha(0f);
        row.animate().alpha(1f).setDuration(180).start();
        chatContainer.addView(row, rLp);
        scrollToBottom();

        BubbleViews bv = new BubbleViews();
        bv.bubble = bubble;
        bv.body = body;
        bv.meta = meta;
        return bv;
    }

    private void updateTtsButton() {
        btnTtsToggle.setText(ttsAutoSpeak ? "🔊" : "🔇");
        btnTtsToggle.setTextColor(ttsAutoSpeak ? QaiTheme.CYAN : QaiTheme.TEXT_DIM);
    }

    private boolean hasAllFilesAccess() {
        return Build.VERSION.SDK_INT < 30 || Environment.isExternalStorageManager();
    }

    private void requestAllFilesPermission() {
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                startActivity(new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                        Uri.parse("package:" + getPackageName())));
            } catch (Exception e) {
                startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            }
        }
    }

    private void showWatchInstallGuide(TextView wDesc) {
        try {
            File saved = WearInstaller.saveToDownloads(this);
            wDesc.setText("✓ Saved to " + saved.getAbsolutePath());
            wDesc.setTextColor(QaiTheme.GREEN);
        } catch (Exception e) {
            Toast.makeText(this, "Failed to extract APK: " + e.getMessage(), Toast.LENGTH_LONG).show();
            return;
        }

        String sideloaderPkg = WearInstaller.findInstalledSideloader(this);
        if (sideloaderPkg != null) {
            Toast.makeText(this, "APK saved to Downloads — select QAI-WearOS.apk inside sideloader", Toast.LENGTH_LONG).show();
            WearInstaller.launchSideloader(this, sideloaderPkg);
            return;
        }

        if (!apiServer.isRunning()) toggleApiBridge();
        String watchUrl = "http://" + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort + "/wear/QAI-WearOS.apk";

        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(12), dp(20), dp(8));

        TextView msg = new TextView(this);
        msg.setTextColor(QaiTheme.TEXT_PRIMARY);
        msg.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        msg.setLineSpacing(dp(3), 1f);
        msg.setText("Android doesn't allow direct silent installs to Wear OS watches.\n\n"
                + "QAI-WearOS.apk is already saved to:\n"
                + "/sdcard/Download/QAI-WearOS.apk\n\n"
                + "Fastest ways to install on your watch:\n"
                + "1. Tap 'Get Wear Installer 2' below, enable Wireless debugging on your watch, and pick QAI-WearOS.apk.\n"
                + "2. Or download directly on your watch browser:\n" + watchUrl + "\n"
                + "3. Or from PC: adb install -r QAI-WearOS.apk");
        msg.setTextIsSelectable(true);
        box.addView(msg);

        new android.app.AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Install Q AI on Wear OS Watch")
                .setView(box)
                .setNeutralButton("Share APK", (d, w) -> {
                    try { WearInstaller.shareToWatch(this); } catch (Exception ignored) {}
                })
                .setNegativeButton("Copy URL", (d, w) -> {
                    ClipboardManager cm = (ClipboardManager) getSystemService(Context.CLIPBOARD_SERVICE);
                    if (cm != null) cm.setPrimaryClip(ClipData.newPlainText("QAI Watch URL", watchUrl));
                    Toast.makeText(this, "Copied: " + watchUrl, Toast.LENGTH_LONG).show();
                })
                .setPositiveButton("Get Wear Installer 2", (d, w) -> WearInstaller.openPlayStoreWearInstaller(this))
                .show();
    }

    private void openDefaultAssistantSettings() {
        try { startActivity(new Intent(Settings.ACTION_VOICE_INPUT_SETTINGS)); }
        catch (Exception e) {
            try { startActivity(new Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS)); }
            catch (Exception ignored) {}
        }
    }

    @Override
    public void onRequestPermissionsResult(int req, String[] perms, int[] res) {
        super.onRequestPermissionsResult(req, perms, res);
        if (req == REQ_AUDIO_PERM && res.length > 0 && res[0] == PackageManager.PERMISSION_GRANTED && pendingVoiceAssist) {
            pendingVoiceAssist = false;
            startListening();
        }
    }

    private LinearLayout.LayoutParams matchWrap() {
        return new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
    }

    private void scrollToBottom() {
        chatScroll.post(() -> chatScroll.fullScroll(ScrollView.FOCUS_DOWN));
    }

    private int dp(int v) { return QaiTheme.dp(this, v); }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        if (speechRecognizer != null) speechRecognizer.destroy();
        if (tts != null) { tts.stop(); tts.shutdown(); }
        apiServer.stop();
        imageRuntime.cancel();
        runtime.stop();
        executor.shutdownNow();
        imageExecutor.shutdownNow();
    }
}
