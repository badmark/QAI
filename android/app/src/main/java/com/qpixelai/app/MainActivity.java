package com.qpixelai.app;

import android.Manifest;
import android.app.Activity;
import android.app.AlertDialog;
import android.content.Intent;
import android.content.SharedPreferences;
import android.content.pm.PackageManager;
import android.media.MediaScannerConnection;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Color;
import android.graphics.Typeface;
import android.graphics.drawable.GradientDrawable;
import android.net.Uri;
import android.os.Build;
import android.os.Bundle;
import android.os.Environment;
import android.provider.Settings;
import android.speech.RecognitionListener;
import android.speech.RecognizerIntent;
import android.speech.SpeechRecognizer;
import android.speech.tts.TextToSpeech;
import android.util.TypedValue;
import android.view.Gravity;
import android.view.Menu;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.PopupMenu;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;
import android.widget.Toast;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.atomic.AtomicBoolean;

public class MainActivity extends Activity {
    public static final String EXTRA_LAUNCH_VOICE_ASSIST = "com.qpixelai.app.VOICE_ASSIST";
    private static final int REQ_AUDIO_PERM = 2001;

    /* Device identity constants (customized per fork: QAI-P11 vs QAI-S25) */
    private static final String APP_BRAND    = "QAI-P11";
    private static final String DEVICE_SHORT = "Pixel 11 Pro · Tensor G6";
    private static final String DEVICE_FULL  = "Pixel 11 Pro (Tensor G6)";

    /* Modern OLED-friendly dark palette */
    private static final int COL_BG          = 0xFF0A0D12;
    private static final int COL_SURFACE     = 0xFF111622;
    private static final int COL_CARD        = 0xFF171E2E;
    private static final int COL_BORDER      = 0xFF253047;
    private static final int COL_ACCENT      = 0xFF3B82F6;
    private static final int COL_ACCENT_DARK = 0xFF1D4ED8;
    private static final int COL_GREEN       = 0xFF10B981;
    private static final int COL_AMBER       = 0xFFF59E0B;
    private static final int COL_RED         = 0xFFEF4444;
    private static final int COL_TEXT        = 0xFFF8FAFC;
    private static final int COL_TEXT_MUTED  = 0xFF94A3B8;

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

    /* Voice: TTS + STT */
    private TextToSpeech tts;
    private boolean ttsReady = false;
    private boolean ttsAutoSpeak = true;
    private SpeechRecognizer speechRecognizer;
    private boolean listening = false;
    private boolean pendingVoiceAssist = false;

    /* Main UI views */
    private TextView statusDot;
    private Button btnTtsToggle;
    private ScrollView chatScroll;
    private LinearLayout chatContainer;
    private LinearLayout emptyHero;
    private TextView heroStatus;
    private ProgressBar heroProgress;
    private Button btnHeroAction;
    private EditText promptInput;
    private Button btnMic;
    private Button btnSend;

    /* Saved API config */
    private int savedApiPort = 8080;
    private String savedApiKey = "";

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        SharedPreferences prefs = getSharedPreferences("qai_prefs", MODE_PRIVATE);
        selectedImageModelKey = prefs.getString("selected_image_model", ImageGenRuntime.MODEL_KEY_SDXS);
        imageSaveDir = prefs.getString("image_save_dir", ImageGenRuntime.OUTPUT_GALLERY_DIR);
        exportSaveDir = prefs.getString("export_save_dir", ChatExporter.DEFAULT_EXPORT_DIR);
        imageRuntime.setSelectedModelKey(selectedImageModelKey);
        imageRuntime.setOutputDirPath(imageSaveDir);
        apiServer = new OpenAiServer(getApplicationContext(), runtime, imageRuntime, DEVICE_FULL);

        Window w = getWindow();
        w.setStatusBarColor(COL_BG);
        w.setNavigationBarColor(COL_BG);

        initTts();
        buildUi();
        refreshModelUi();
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
        refreshModelUi();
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
            if (!runtime.isReady() && !loadingModel && hasAllFilesAccess()
                    && Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR).ready) {
                startQwen4Engine();
            }
            promptInput.postDelayed(this::startListening, 350);
        }
    }

    private void initTts() {
        tts = new TextToSpeech(this, status -> {
            if (status == TextToSpeech.SUCCESS) {
                tts.setLanguage(Locale.US);
                tts.setSpeechRate(1.05f);
                ttsReady = true;
            }
        });
    }

    private void speakText(String text) {
        if (!ttsAutoSpeak || !ttsReady || tts == null || text == null || text.trim().isEmpty()) return;
        String clean = text.replaceAll("[*`#_~]", " ").trim();
        if (clean.length() > 1500) clean = clean.substring(0, 1500);
        tts.speak(clean, TextToSpeech.QUEUE_FLUSH, null, "qai_reply");
    }

    private void stopSpeaking() {
        if (tts != null && ttsReady) tts.stop();
    }

    /* ==================== CLEAN MODERN UI ==================== */

    private void buildUi() {
        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);

        root.setOnApplyWindowInsetsListener((v, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets sys = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(sys.left, sys.top, sys.right, sys.bottom);
            }
            return insets;
        });

        /* Minimalist Top App Bar */
        LinearLayout topBar = new LinearLayout(this);
        topBar.setOrientation(LinearLayout.HORIZONTAL);
        topBar.setGravity(Gravity.CENTER_VERTICAL);
        topBar.setBackgroundColor(COL_BG);
        topBar.setPadding(dp(12), dp(10), dp(12), dp(10));

        Button btnMenu = makeIconBtn("☰", COL_TEXT);
        btnMenu.setOnClickListener(this::showMainMenu);
        topBar.addView(btnMenu);

        LinearLayout titleWrap = new LinearLayout(this);
        titleWrap.setOrientation(LinearLayout.VERTICAL);
        titleWrap.setPadding(dp(10), 0, dp(8), 0);

        TextView title = new TextView(this);
        title.setText(APP_BRAND);
        title.setTextColor(COL_TEXT);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 18f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        titleWrap.addView(title);

        statusDot = new TextView(this);
        statusDot.setText("● Tap to load Qwen4-35B");
        statusDot.setTextColor(COL_AMBER);
        statusDot.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        statusDot.setOnClickListener(v -> showModelSetupDialog());
        titleWrap.addView(statusDot);

        topBar.addView(titleWrap, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        btnTtsToggle = makeIconBtn("🔊", COL_ACCENT);
        btnTtsToggle.setOnClickListener(v -> {
            ttsAutoSpeak = !ttsAutoSpeak;
            if (!ttsAutoSpeak) stopSpeaking();
            updateTtsButton();
            Toast.makeText(this, ttsAutoSpeak ? "Voice replies ON" : "Voice replies muted", Toast.LENGTH_SHORT).show();
        });
        topBar.addView(btnTtsToggle);

        Button btnNew = makeIconBtn("＋", COL_TEXT);
        LinearLayout.LayoutParams newLp = new LinearLayout.LayoutParams(dp(40), dp(40));
        newLp.leftMargin = dp(4);
        btnNew.setOnClickListener(v -> resetConversation());
        topBar.addView(btnNew, newLp);

        root.addView(topBar);

        /* Subtle 1px divider */
        View div = new View(this);
        div.setBackgroundColor(0xFF1A2233);
        root.addView(div, new LinearLayout.LayoutParams(LinearLayout.LayoutParams.MATCH_PARENT, 1));

        /* Chat Scroll Area */
        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(dp(16), dp(14), dp(16), dp(16));

        /* Clean Empty-State Hero */
        emptyHero = new LinearLayout(this);
        emptyHero.setOrientation(LinearLayout.VERTICAL);
        emptyHero.setGravity(Gravity.CENTER_HORIZONTAL);
        emptyHero.setPadding(dp(12), dp(28), dp(12), dp(20));

        int logoResId = getResources().getIdentifier("qai_logo", "drawable", getPackageName());
        if (logoResId != 0) {
            ImageView heroLogo = new ImageView(this);
            heroLogo.setImageResource(logoResId);
            heroLogo.setScaleType(ImageView.ScaleType.FIT_CENTER);
            LinearLayout.LayoutParams logoLp = new LinearLayout.LayoutParams(dp(76), dp(76));
            logoLp.bottomMargin = dp(12);
            emptyHero.addView(heroLogo, logoLp);
        }

        TextView heroTitle = new TextView(this);
        heroTitle.setText(APP_BRAND);
        heroTitle.setTextColor(COL_TEXT);
        heroTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 28f);
        heroTitle.setTypeface(Typeface.DEFAULT_BOLD);
        heroTitle.setGravity(Gravity.CENTER);
        emptyHero.addView(heroTitle);

        TextView heroSub = new TextView(this);
        heroSub.setText("Qwen4-35B-A3B · " + DEVICE_SHORT + "\n100% On-Device Private AI");
        heroSub.setTextColor(COL_TEXT_MUTED);
        heroSub.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        heroSub.setGravity(Gravity.CENTER);
        heroSub.setPadding(0, dp(6), 0, dp(20));
        emptyHero.addView(heroSub);

        heroStatus = new TextView(this);
        heroStatus.setTextColor(COL_TEXT_MUTED);
        heroStatus.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        heroStatus.setGravity(Gravity.CENTER);
        heroStatus.setPadding(0, 0, 0, dp(12));
        emptyHero.addView(heroStatus);

        heroProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        heroProgress.setIndeterminate(true);
        heroProgress.setVisibility(View.GONE);
        LinearLayout.LayoutParams hpLp = new LinearLayout.LayoutParams(dp(220), dp(6));
        hpLp.bottomMargin = dp(12);
        emptyHero.addView(heroProgress, hpLp);

        btnHeroAction = makePillBtn("Load Qwen4-35B-A3B", COL_ACCENT, Color.WHITE, dp(24));
        btnHeroAction.setPadding(dp(24), dp(12), dp(24), dp(12));
        btnHeroAction.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14.5f);
        btnHeroAction.setOnClickListener(v -> onHeroActionClick());
        LinearLayout.LayoutParams haLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        haLp.bottomMargin = dp(28);
        emptyHero.addView(btnHeroAction, haLp);

        /* Prompt Suggestion Chips */
        addSuggestionChip(emptyHero, "Explain how Mixture-of-Experts works in 3 sentences");
        addSuggestionChip(emptyHero, "/imagine neon rain in Tokyo at night, cinematic");
        addSuggestionChip(emptyHero, "Write a clean Python function to parse JSON");

        chatContainer.addView(emptyHero);
        chatScroll.addView(chatContainer);
        root.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        /* Modern Floating Pill Composer */
        LinearLayout composerOuter = new LinearLayout(this);
        composerOuter.setOrientation(LinearLayout.VERTICAL);
        composerOuter.setPadding(dp(12), dp(8), dp(12), dp(12));
        composerOuter.setBackgroundColor(COL_BG);

        LinearLayout pill = new LinearLayout(this);
        pill.setOrientation(LinearLayout.HORIZONTAL);
        pill.setGravity(Gravity.CENTER_VERTICAL);
        pill.setBackground(roundedBox(COL_SURFACE, COL_BORDER, dp(26)));
        pill.setPadding(dp(6), dp(5), dp(6), dp(5));

        btnMic = makeCircleBtn("🎤", COL_CARD, COL_TEXT);
        btnMic.setOnClickListener(v -> toggleVoiceInput());
        pill.addView(btnMic, new LinearLayout.LayoutParams(dp(40), dp(40)));

        promptInput = new EditText(this);
        promptInput.setHint("Ask anything or /imagine...");
        promptInput.setHintTextColor(0xFF64748B);
        promptInput.setTextColor(COL_TEXT);
        promptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        promptInput.setBackground(null);
        promptInput.setPadding(dp(10), dp(8), dp(10), dp(8));
        promptInput.setMaxLines(4);
        pill.addView(promptInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        btnSend = makeCircleBtn("↑", COL_ACCENT, Color.WHITE);
        btnSend.setOnClickListener(v -> onSendClicked());
        pill.addView(btnSend, new LinearLayout.LayoutParams(dp(40), dp(40)));

        composerOuter.addView(pill);
        root.addView(composerOuter);

        setContentView(root);
        updateTtsButton();
    }

    private void addSuggestionChip(LinearLayout parent, String text) {
        TextView chip = new TextView(this);
        chip.setText(text);
        chip.setTextColor(COL_TEXT_MUTED);
        chip.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        chip.setBackground(roundedBox(COL_SURFACE, COL_BORDER, dp(14)));
        chip.setPadding(dp(16), dp(11), dp(16), dp(11));
        chip.setOnClickListener(v -> {
            promptInput.setText(text);
            onSendClicked();
        });
        LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        lp.bottomMargin = dp(8);
        parent.addView(chip, lp);
    }

    private void updateTtsButton() {
        btnTtsToggle.setText(ttsAutoSpeak ? "🔊" : "🔇");
        btnTtsToggle.setTextColor(ttsAutoSpeak ? COL_ACCENT : COL_TEXT_MUTED);
    }

    /* ==================== POPUP MENU & CLEAN MODAL DIALOGS ==================== */

    private void showMainMenu(View anchor) {
        PopupMenu pm = new PopupMenu(this, anchor);
        Menu m = pm.getMenu();
        m.add(0, 1, 0, runtime.isReady() ? "Model Setup (Qwen4 Ready ✓)" : "Model Setup (Load Qwen4-35B)");
        File imgModel = ImageGenRuntime.findInstalledModel(selectedImageModelKey);
        m.add(0, 2, 1, imgModel != null ? "Image Generation (Ready ✓)" : "Image Generation (Download Model)");
        m.add(0, 3, 2, apiServer.isRunning() ? "OpenAI API Server (Running ●)" : "OpenAI API Server (Off)");
        m.add(0, 4, 3, "Voice & Default Assistant (Replace Gemini)");
        m.add(0, 5, 4, "Export Chat (.md / .pdf)");
        m.add(0, 6, 5, "Save Locations (Images & Exports)");
        m.add(0, 7, 6, "New Chat");

        pm.setOnMenuItemClickListener(item -> {
            switch (item.getItemId()) {
                case 1: showModelSetupDialog(); return true;
                case 2: showImageGenDialog(); return true;
                case 3: showApiServerDialog(); return true;
                case 4: showVoiceAssistantDialog(); return true;
                case 5: showExportChatDialog(); return true;
                case 6: showSaveLocationsDialog(); return true;
                case 7: resetConversation(); return true;
                default: return false;
            }
        });
        pm.show();
    }

    private void showModelSetupDialog() {
        LinearLayout box = makeDialogContainer();
        boolean permOk = hasAllFilesAccess();
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        double availGb = Qwen4Runtime.readAvailableRamGb();
        double totalGb = Qwen4Runtime.readDeviceRamGb();
        int hot = Qwen4Runtime.computeHotExperts(availGb);

        TextView info = new TextView(this);
        info.setTextColor(COL_TEXT);
        info.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        info.setLineSpacing(dp(3), 1f);
        info.setText(String.format(Locale.US,
                "Folder: %s\n\n"
                + "Storage Access: %s\n"
                + "Model Pack: %d/%d files (%.1f GB)\n"
                + "RAM: %.1f GB free / %.1f GB total\n"
                + "Hot Experts: %d / 256 in RAM (LMKD-safe)\n"
                + "Engine State: %s",
                st.dir.getAbsolutePath(),
                permOk ? "Granted ✓" : "Required ⚠",
                st.foundCount, st.totalCount, st.totalBytes / 1e9,
                availGb, totalGb, hot,
                runtime.isReady() ? "Loaded & Ready ✓" : "Not loaded"));
        box.addView(info);

        AlertDialog.Builder b = new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Qwen4-35B-A3B Setup")
                .setView(box)
                .setNegativeButton("Close", null);

        if (!permOk) {
            b.setPositiveButton("Grant Storage Access", (d, w) -> requestAllFilesPermission());
        } else if (runtime.isReady()) {
            b.setPositiveButton("Unload Model", (d, w) -> {
                runtime.stop();
                refreshModelUi();
                Toast.makeText(this, "Qwen4 unloaded from RAM", Toast.LENGTH_SHORT).show();
            });
        } else if (st.ready) {
            b.setPositiveButton("Load Qwen4-35B-A3B", (d, w) -> startQwen4Engine());
        }
        b.show();
    }

    private void showImageGenDialog() {
        LinearLayout box = makeDialogContainer();

        TextView status = new TextView(this);
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        status.setPadding(0, 0, 0, dp(10));
        box.addView(status);

        /* Step 1: Clear Model Selector (tapping selects, NEVER auto-downloads!) */
        LinearLayout selRow = new LinearLayout(this);
        selRow.setOrientation(LinearLayout.HORIZONTAL);
        selRow.setPadding(0, dp(4), 0, dp(10));

        Button bSdxs = makePillBtn("SDXS-512 (683MB)", COL_CARD, COL_TEXT, dp(10));
        bSdxs.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        l1.rightMargin = dp(6);
        selRow.addView(bSdxs, l1);

        Button bTurbo = makePillBtn("SD-Turbo (1.8GB)", COL_CARD, COL_TEXT, dp(10));
        bTurbo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        selRow.addView(bTurbo, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        box.addView(selRow);

        ProgressBar dlBar = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        dlBar.setMax(100);
        dlBar.setVisibility(View.GONE);
        LinearLayout.LayoutParams barLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
        barLp.bottomMargin = dp(8);
        box.addView(dlBar, barLp);

        /* Step 2: Explicit Download / Cancel button for ONLY the selected model */
        Button btnDownloadSelected = makePillBtn("Download Selected Model", COL_ACCENT, Color.WHITE, dp(10));
        btnDownloadSelected.setPadding(dp(14), dp(10), dp(14), dp(10));
        LinearLayout.LayoutParams dlBtnLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        dlBtnLp.bottomMargin = dp(12);
        box.addView(btnDownloadSelected, dlBtnLp);

        EditText imgPrompt = new EditText(this);
        imgPrompt.setHint("Or enter an image prompt here...");
        imgPrompt.setTextColor(COL_TEXT);
        imgPrompt.setHintTextColor(0xFF64748B);
        imgPrompt.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        imgPrompt.setPadding(dp(12), dp(10), dp(12), dp(10));
        box.addView(imgPrompt);

        final Runnable refreshDialog = () -> {
            boolean isSdxs = ImageGenRuntime.MODEL_KEY_SDXS.equals(selectedImageModelKey);
            bSdxs.setText((isSdxs ? "● " : "○ ") + "SDXS-512 (683MB)");
            bSdxs.setBackground(roundedBox(isSdxs ? COL_ACCENT_DARK : COL_CARD, isSdxs ? COL_ACCENT : COL_BORDER, dp(10)));
            bSdxs.setTextColor(isSdxs ? Color.WHITE : COL_TEXT_MUTED);

            bTurbo.setText((!isSdxs ? "● " : "○ ") + "SD-Turbo (1.8GB)");
            bTurbo.setBackground(roundedBox(!isSdxs ? COL_ACCENT_DARK : COL_CARD, !isSdxs ? COL_ACCENT : COL_BORDER, dp(10)));
            bTurbo.setTextColor(!isSdxs ? Color.WHITE : COL_TEXT_MUTED);

            File exact = ImageGenRuntime.findModelByKey(selectedImageModelKey,
                    ImageGenRuntime.DEFAULT_MODELS_DIR, ImageGenRuntime.ALT_MODELS_DIR, "/sdcard/Download");
            String label = ImageGenRuntime.displayNameForKey(selectedImageModelKey);

            if (downloadingModel) {
                btnDownloadSelected.setText("Cancel Download");
                btnDownloadSelected.setBackground(roundedBox(COL_RED, COL_RED, dp(10)));
                dlBar.setVisibility(View.VISIBLE);
            } else if (exact != null) {
                int steps = ImageGenRuntime.defaultStepsFor(exact);
                status.setText(String.format(Locale.US,
                        "✓ Selected & Ready: %s\n   %.0f MB · %d step%s · 512×512 CPU",
                        exact.getName(), exact.length() / 1e6, steps, steps > 1 ? "s" : ""));
                status.setTextColor(COL_GREEN);
                btnDownloadSelected.setText("✓ Installed (" + (isSdxs ? "SDXS-512" : "SD-Turbo") + ")");
                btnDownloadSelected.setBackground(roundedBox(0xFF102A22, COL_GREEN, dp(10)));
                btnDownloadSelected.setTextColor(COL_GREEN);
                dlBar.setVisibility(View.GONE);
            } else {
                status.setText("Selected: " + label + "\nNot downloaded yet — tap Download below.");
                status.setTextColor(COL_AMBER);
                btnDownloadSelected.setText("Download " + (isSdxs ? "SDXS-512 (683 MB)" : "SD-Turbo (1.85 GB)"));
                btnDownloadSelected.setBackground(roundedBox(COL_ACCENT, COL_ACCENT, dp(10)));
                btnDownloadSelected.setTextColor(Color.WHITE);
                dlBar.setVisibility(View.GONE);
            }
        };

        bSdxs.setOnClickListener(v -> {
            if (downloadingModel) return;
            selectImageModel(ImageGenRuntime.MODEL_KEY_SDXS);
            refreshDialog.run();
        });
        bTurbo.setOnClickListener(v -> {
            if (downloadingModel) return;
            selectImageModel(ImageGenRuntime.MODEL_KEY_SDTURBO);
            refreshDialog.run();
        });
        btnDownloadSelected.setOnClickListener(v -> {
            if (downloadingModel) {
                downloadCancelFlag.set(true);
                return;
            }
            File already = ImageGenRuntime.findModelByKey(selectedImageModelKey,
                    ImageGenRuntime.DEFAULT_MODELS_DIR, ImageGenRuntime.ALT_MODELS_DIR, "/sdcard/Download");
            if (already != null) {
                Toast.makeText(this, already.getName() + " is already installed and ready!", Toast.LENGTH_SHORT).show();
                return;
            }
            String url = ImageGenRuntime.urlForKey(selectedImageModelKey);
            String fname = ImageGenRuntime.filenameForKey(selectedImageModelKey);
            downloadInDialog(url, fname, status, dlBar, refreshDialog);
        });

        refreshDialog.run();

        AlertDialog dlg = new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Image Generation (CPU)")
                .setView(box)
                .setNegativeButton("Close", null)
                .setPositiveButton("Generate", (d, w) -> {
                    String p = imgPrompt.getText().toString().trim();
                    if (!p.isEmpty()) runImageGeneration(p);
                })
                .create();
        dlg.show();
    }

    private void selectImageModel(String key) {
        selectedImageModelKey = ImageGenRuntime.MODEL_KEY_SDTURBO.equals(key)
                ? ImageGenRuntime.MODEL_KEY_SDTURBO : ImageGenRuntime.MODEL_KEY_SDXS;
        imageRuntime.setSelectedModelKey(selectedImageModelKey);
        getSharedPreferences("qai_prefs", MODE_PRIVATE)
                .edit()
                .putString("selected_image_model", selectedImageModelKey)
                .apply();
    }

    private void downloadInDialog(String url, String filename, TextView status, ProgressBar bar, Runnable onStateChange) {
        if (downloadingModel) return;
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        downloadingModel = true;
        downloadCancelFlag.set(false);
        bar.setVisibility(View.VISIBLE);
        bar.setProgress(0);
        status.setText("Downloading " + filename + "...");
        status.setTextColor(COL_AMBER);
        onStateChange.run();

        imageExecutor.execute(() -> ImageGenRuntime.downloadModel(
                url, filename, ImageGenRuntime.DEFAULT_MODELS_DIR, downloadCancelFlag,
                new ImageGenRuntime.DownloadListener() {
                    @Override
                    public void onProgress(long dl, long tot) {
                        runOnUiThread(() -> {
                            if (tot > 0) {
                                int pct = (int) ((100L * dl) / tot);
                                bar.setProgress(pct);
                                status.setText(String.format(Locale.US, "Downloading %s: %.1f / %.1f MB (%d%%)",
                                        filename, dl / 1e6, tot / 1e6, pct));
                            }
                        });
                    }
                    @Override
                    public void onComplete(File modelFile) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            bar.setVisibility(View.GONE);
                            onStateChange.run();
                            Toast.makeText(MainActivity.this, "Downloaded " + modelFile.getName(), Toast.LENGTH_SHORT).show();
                        });
                    }
                    @Override
                    public void onError(String message) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            bar.setVisibility(View.GONE);
                            onStateChange.run();
                            status.setText("✗ " + message);
                            status.setTextColor(COL_RED);
                        });
                    }
                }));
    }

    private void showApiServerDialog() {
        LinearLayout box = makeDialogContainer();

        TextView status = new TextView(this);
        status.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        status.setTextIsSelectable(true);
        status.setPadding(0, 0, 0, dp(10));
        if (apiServer.isRunning()) {
            status.setText(String.format(Locale.US,
                    "✓ Running at http://%s:%d/v1\nAuth: %s\nEndpoints: /v1/chat/completions, /v1/images/generations, /v1/models",
                    OpenAiServer.getLocalIpAddress(), apiServer.getPort(),
                    apiServer.isAuthEnabled() ? "Bearer API key" : "Open (no key required)"));
            status.setTextColor(COL_GREEN);
        } else {
            status.setText("Stopped · Leave API key blank for open access.");
            status.setTextColor(COL_TEXT_MUTED);
        }
        box.addView(status);

        EditText portIn = new EditText(this);
        portIn.setText(String.valueOf(savedApiPort));
        portIn.setHint("Port (default 8080)");
        portIn.setTextColor(COL_TEXT);
        portIn.setHintTextColor(0xFF64748B);
        portIn.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        portIn.setPadding(dp(12), dp(8), dp(12), dp(8));
        LinearLayout.LayoutParams pLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        pLp.bottomMargin = dp(8);
        box.addView(portIn, pLp);

        EditText keyIn = new EditText(this);
        keyIn.setText(savedApiKey);
        keyIn.setHint("Optional API key (blank = no auth)");
        keyIn.setTextColor(COL_TEXT);
        keyIn.setHintTextColor(0xFF64748B);
        keyIn.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        keyIn.setPadding(dp(12), dp(8), dp(12), dp(8));
        box.addView(keyIn);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("OpenAI-Compatible API")
                .setView(box)
                .setNegativeButton("Close", null)
                .setPositiveButton(apiServer.isRunning() ? "Stop Server" : "Start Server", (d, w) -> {
                    if (apiServer.isRunning()) {
                        apiServer.stop();
                        Toast.makeText(this, "API Server stopped", Toast.LENGTH_SHORT).show();
                    } else {
                        try {
                            savedApiPort = Integer.parseInt(portIn.getText().toString().trim());
                        } catch (Exception ignored) { savedApiPort = 8080; }
                        savedApiKey = keyIn.getText().toString().trim();
                        try {
                            apiServer.start(savedApiPort, savedApiKey);
                            Toast.makeText(this, "API running at http://"
                                    + OpenAiServer.getLocalIpAddress() + ":" + savedApiPort + "/v1",
                                    Toast.LENGTH_LONG).show();
                        } catch (Exception e) {
                            Toast.makeText(this, "Failed: " + e.getMessage(), Toast.LENGTH_LONG).show();
                        }
                    }
                })
                .show();
    }

    private void showVoiceAssistantDialog() {
        LinearLayout box = makeDialogContainer();

        boolean micOk = checkSelfPermission(Manifest.permission.RECORD_AUDIO) == PackageManager.PERMISSION_GRANTED;
        TextView info = new TextView(this);
        info.setTextColor(COL_TEXT);
        info.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        info.setLineSpacing(dp(3), 1f);
        info.setText("Make " + APP_BRAND + " your default local AI assistant instead of Gemini:\n\n"
                + "• Voice Replies (TTS): " + (ttsAutoSpeak ? "ON ✓" : "Muted") + "\n"
                + "• Microphone (STT): " + (micOk ? "Granted ✓" : "Tap Mic to grant") + "\n\n"
                + "Tap 'Choose Default Assistant' below → Digital assistant app → select " + APP_BRAND + ".");
        box.addView(info);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Voice & Default Assistant")
                .setView(box)
                .setNeutralButton(ttsAutoSpeak ? "Mute TTS" : "Enable TTS", (d, w) -> {
                    ttsAutoSpeak = !ttsAutoSpeak;
                    if (!ttsAutoSpeak) stopSpeaking();
                    updateTtsButton();
                })
                .setNegativeButton("Close", null)
                .setPositiveButton("Choose Default Assistant", (d, w) -> openDefaultAssistantSettings())
                .show();
    }

    private void showSaveLocationsDialog() {
        LinearLayout box = makeDialogContainer();

        TextView lblImg = new TextView(this);
        lblImg.setText("Automatic Image Save Folder:");
        lblImg.setTextColor(COL_TEXT);
        lblImg.setTypeface(Typeface.DEFAULT_BOLD);
        lblImg.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        lblImg.setPadding(0, 0, 0, dp(6));
        box.addView(lblImg);

        EditText imgDirIn = new EditText(this);
        imgDirIn.setText(imageSaveDir);
        imgDirIn.setTextColor(COL_TEXT);
        imgDirIn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        imgDirIn.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        imgDirIn.setPadding(dp(12), dp(8), dp(12), dp(8));
        box.addView(imgDirIn);

        LinearLayout imgPresets = new LinearLayout(this);
        imgPresets.setOrientation(LinearLayout.HORIZONTAL);
        imgPresets.setPadding(0, dp(6), 0, dp(14));
        String[][] presets = new String[][] {
                { "Pictures/QAI", "/sdcard/Pictures/QAI" },
                { "Downloads", "/sdcard/Download/QAI/Images" },
                { "DCIM/QAI", "/sdcard/DCIM/QAI" }
        };
        for (int i = 0; i < presets.length; i++) {
            final String pPath = presets[i][1];
            Button pb = makePillBtn(presets[i][0], COL_CARD, COL_TEXT_MUTED, dp(8));
            pb.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
            pb.setOnClickListener(v -> imgDirIn.setText(pPath));
            LinearLayout.LayoutParams lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
            if (i < presets.length - 1) lp.rightMargin = dp(4);
            imgPresets.addView(pb, lp);
        }
        box.addView(imgPresets);

        TextView lblExp = new TextView(this);
        lblExp.setText("Chat Export Folder (.md / .pdf):");
        lblExp.setTextColor(COL_TEXT);
        lblExp.setTypeface(Typeface.DEFAULT_BOLD);
        lblExp.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        lblExp.setPadding(0, 0, 0, dp(6));
        box.addView(lblExp);

        EditText expDirIn = new EditText(this);
        expDirIn.setText(exportSaveDir);
        expDirIn.setTextColor(COL_TEXT);
        expDirIn.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        expDirIn.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        expDirIn.setPadding(dp(12), dp(8), dp(12), dp(8));
        box.addView(expDirIn);

        new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Automatic Save Locations")
                .setView(box)
                .setNegativeButton("Cancel", null)
                .setPositiveButton("Save Paths", (d, w) -> {
                    String newImg = imgDirIn.getText().toString().trim();
                    String newExp = expDirIn.getText().toString().trim();
                    if (!newImg.isEmpty()) imageSaveDir = newImg;
                    if (!newExp.isEmpty()) exportSaveDir = newExp;
                    imageRuntime.setOutputDirPath(imageSaveDir);
                    getSharedPreferences("qai_prefs", MODE_PRIVATE).edit()
                            .putString("image_save_dir", imageSaveDir)
                            .putString("export_save_dir", exportSaveDir)
                            .apply();
                    Toast.makeText(this, "Saved! Images → " + imageSaveDir, Toast.LENGTH_LONG).show();
                })
                .show();
    }

    private void showExportChatDialog() {
        LinearLayout box = makeDialogContainer();

        TextView info = new TextView(this);
        info.setTextColor(COL_TEXT);
        info.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        info.setLineSpacing(dp(3), 1f);
        info.setPadding(0, 0, 0, dp(14));
        info.setText(String.format(Locale.US,
                "Messages in current chat: %d\nExport folder: %s",
                chatHistory.size(), exportSaveDir));
        box.addView(info);

        LinearLayout btnRow = new LinearLayout(this);
        btnRow.setOrientation(LinearLayout.HORIZONTAL);

        Button btnMd = makePillBtn("Export Markdown (.md)", COL_ACCENT_DARK, Color.WHITE, dp(10));
        btnMd.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        LinearLayout.LayoutParams l1 = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        l1.rightMargin = dp(6);
        btnRow.addView(btnMd, l1);

        Button btnPdf = makePillBtn("Export PDF (.pdf)", COL_ACCENT, Color.WHITE, dp(10));
        btnPdf.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        btnRow.addView(btnPdf, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));
        box.addView(btnRow);

        AlertDialog dlg = new AlertDialog.Builder(this, android.R.style.Theme_DeviceDefault_Dialog_Alert)
                .setTitle("Export Chat")
                .setView(box)
                .setNeutralButton("Change Folder", (d, w) -> showSaveLocationsDialog())
                .setNegativeButton("Close", null)
                .create();

        btnMd.setOnClickListener(v -> {
            dlg.dismiss();
            exportCurrentChat(false);
        });
        btnPdf.setOnClickListener(v -> {
            dlg.dismiss();
            exportCurrentChat(true);
        });
        dlg.show();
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
        final List<ChatExporter.ChatTurn> snapshot = new ArrayList<>(chatHistory);
        imageExecutor.execute(() -> {
            try {
                File outDir = new File(exportSaveDir);
                File exported = asPdf
                        ? ChatExporter.exportPdf(snapshot, APP_BRAND, DEVICE_FULL, outDir)
                        : ChatExporter.exportMarkdown(snapshot, APP_BRAND, DEVICE_FULL, outDir);
                MediaScannerConnection.scanFile(getApplicationContext(),
                        new String[] { exported.getAbsolutePath() }, null, null);
                runOnUiThread(() -> Toast.makeText(this,
                        "Exported: " + exported.getAbsolutePath(), Toast.LENGTH_LONG).show());
            } catch (Exception e) {
                runOnUiThread(() -> Toast.makeText(this,
                        "Export failed: " + e.getMessage(), Toast.LENGTH_LONG).show());
            }
        });
    }

    private void openDefaultAssistantSettings() {
        try {
            startActivity(new Intent(Settings.ACTION_VOICE_INPUT_SETTINGS));
        } catch (Exception e) {
            try {
                startActivity(new Intent(Settings.ACTION_MANAGE_DEFAULT_APPS_SETTINGS));
            } catch (Exception ignored) {
                Toast.makeText(this, "Open Settings → Apps → Default apps → Digital assistant app", Toast.LENGTH_LONG).show();
            }
        }
    }

    /* ==================== VOICE STT (SPEECH-TO-TEXT) ==================== */

    private void toggleVoiceInput() {
        if (listening) {
            stopListening();
        } else {
            startListening();
        }
    }

    private void startListening() {
        if (checkSelfPermission(Manifest.permission.RECORD_AUDIO) != PackageManager.PERMISSION_GRANTED) {
            pendingVoiceAssist = true;
            requestPermissions(new String[] { Manifest.permission.RECORD_AUDIO }, REQ_AUDIO_PERM);
            return;
        }
        if (!SpeechRecognizer.isRecognitionAvailable(this)) {
            Toast.makeText(this, "On-device speech recognition service not available", Toast.LENGTH_SHORT).show();
            return;
        }
        stopSpeaking();

        if (speechRecognizer == null) {
            speechRecognizer = SpeechRecognizer.createSpeechRecognizer(this);
            speechRecognizer.setRecognitionListener(new RecognitionListener() {
                @Override public void onReadyForSpeech(Bundle params) { setMicListening(true); }
                @Override public void onBeginningOfSpeech() {}
                @Override public void onRmsChanged(float rmsdB) {}
                @Override public void onBufferReceived(byte[] buffer) {}
                @Override public void onEndOfSpeech() { setMicListening(false); }
                @Override public void onEvent(int eventType, Bundle params) {}

                @Override
                public void onError(int error) {
                    setMicListening(false);
                }

                @Override
                public void onPartialResults(Bundle partial) {
                    ArrayList<String> list = partial.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty()) {
                        promptInput.setText(list.get(0));
                        promptInput.setSelection(promptInput.getText().length());
                    }
                }

                @Override
                public void onResults(Bundle results) {
                    setMicListening(false);
                    ArrayList<String> list = results.getStringArrayList(SpeechRecognizer.RESULTS_RECOGNITION);
                    if (list != null && !list.isEmpty()) {
                        String spoken = list.get(0).trim();
                        if (!spoken.isEmpty()) {
                            promptInput.setText(spoken);
                            onSendClicked();
                        }
                    }
                }
            });
        }

        Intent intent = new Intent(RecognizerIntent.ACTION_RECOGNIZE_SPEECH);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE_MODEL, RecognizerIntent.LANGUAGE_MODEL_FREE_FORM);
        intent.putExtra(RecognizerIntent.EXTRA_PARTIAL_RESULTS, true);
        intent.putExtra(RecognizerIntent.EXTRA_LANGUAGE, Locale.getDefault());
        setMicListening(true);
        speechRecognizer.startListening(intent);
    }

    private void stopListening() {
        if (speechRecognizer != null) speechRecognizer.stopListening();
        setMicListening(false);
    }

    private void setMicListening(boolean active) {
        listening = active;
        runOnUiThread(() -> {
            btnMic.setBackground(roundedBox(active ? COL_RED : COL_CARD, active ? COL_RED : COL_CARD, dp(20)));
            btnMic.setText(active ? "■" : "🎤");
            promptInput.setHint(active ? "Listening..." : "Ask anything or /imagine...");
        });
    }

    @Override
    public void onRequestPermissionsResult(int requestCode, String[] permissions, int[] grantResults) {
        super.onRequestPermissionsResult(requestCode, permissions, grantResults);
        if (requestCode == REQ_AUDIO_PERM && grantResults.length > 0
                && grantResults[0] == PackageManager.PERMISSION_GRANTED && pendingVoiceAssist) {
            pendingVoiceAssist = false;
            startListening();
        }
    }

    /* ==================== MODEL LOADING & CHAT ==================== */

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

    private void refreshModelUi() {
        boolean permOk = hasAllFilesAccess();
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);

        if (runtime.isReady()) {
            statusDot.setText(String.format(Locale.US, "● Qwen4-35B Ready (%d/256 hot)", runtime.getHotExperts()));
            statusDot.setTextColor(COL_GREEN);
            heroStatus.setText("Qwen4-35B-A3B is loaded in RAM and ready.");
            heroStatus.setTextColor(COL_GREEN);
            btnHeroAction.setVisibility(View.GONE);
            heroProgress.setVisibility(View.GONE);
        } else if (loadingModel) {
            statusDot.setTextColor(COL_AMBER);
            btnHeroAction.setEnabled(false);
            heroProgress.setVisibility(View.VISIBLE);
        } else if (!permOk) {
            statusDot.setText("● Storage access needed");
            statusDot.setTextColor(COL_AMBER);
            heroStatus.setText("Grant storage access to load your 24 GB Qwen4-35B-A3B pack.");
            heroStatus.setTextColor(COL_AMBER);
            btnHeroAction.setVisibility(View.VISIBLE);
            btnHeroAction.setEnabled(true);
            btnHeroAction.setText("Grant Storage Access");
        } else if (!st.ready) {
            statusDot.setText("● Model pack missing");
            statusDot.setTextColor(COL_RED);
            heroStatus.setText(String.format(Locale.US,
                    "Found %d/%d files in %s", st.foundCount, st.totalCount, st.dir.getAbsolutePath()));
            heroStatus.setTextColor(COL_RED);
            btnHeroAction.setVisibility(View.VISIBLE);
            btnHeroAction.setEnabled(true);
            btnHeroAction.setText("Check Model Setup");
        } else {
            double availGb = Qwen4Runtime.readAvailableRamGb();
            int hot = Qwen4Runtime.computeHotExperts(availGb);
            statusDot.setText("● Ready to load · Tap here");
            statusDot.setTextColor(COL_ACCENT);
            heroStatus.setText(String.format(Locale.US,
                    "✓ %d/%d Qwen4 files ready (%.1f GB) · %d/256 hot experts",
                    st.foundCount, st.totalCount, st.totalBytes / 1e9, hot));
            heroStatus.setTextColor(COL_TEXT_MUTED);
            btnHeroAction.setVisibility(View.VISIBLE);
            btnHeroAction.setEnabled(true);
            btnHeroAction.setText("Load Qwen4-35B-A3B");
        }
    }

    private void onHeroActionClick() {
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) {
            showModelSetupDialog();
            return;
        }
        startQwen4Engine();
    }

    private void startQwen4Engine() {
        if (loadingModel || runtime.isReady()) return;
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) return;

        loadingModel = true;
        heroProgress.setVisibility(View.VISIBLE);
        btnHeroAction.setEnabled(false);
        btnHeroAction.setText("Loading Qwen4-35B-A3B...");
        statusDot.setText("● Loading Qwen4-35B...");
        statusDot.setTextColor(COL_AMBER);

        executor.execute(() -> {
            try {
                runtime.start(getApplicationContext(), st.dir, msg -> runOnUiThread(() -> {
                    statusDot.setText("● " + msg);
                    heroStatus.setText(msg);
                }));
                runOnUiThread(() -> {
                    loadingModel = false;
                    refreshModelUi();
                    Toast.makeText(this, "Qwen4-35B-A3B Ready", Toast.LENGTH_SHORT).show();
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    loadingModel = false;
                    heroProgress.setVisibility(View.GONE);
                    btnHeroAction.setEnabled(true);
                    btnHeroAction.setText("Retry Load Qwen4-35B-A3B");
                    statusDot.setText("● Load failed");
                    statusDot.setTextColor(COL_RED);
                    heroStatus.setText("Error: " + e.getMessage());
                    heroStatus.setTextColor(COL_RED);
                });
            }
        });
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
        refreshModelUi();
    }

    private void onSendClicked() {
        if (generating) {
            runtime.cancelCurrent();
            stopSpeaking();
            return;
        }
        String text = promptInput.getText().toString().trim();
        if (text.isEmpty()) return;

        stopSpeaking();

        if (text.startsWith("/imagine ") || text.startsWith("/img ")) {
            String imgPrompt = text.substring(text.indexOf(' ') + 1).trim();
            promptInput.setText("");
            if (!imgPrompt.isEmpty()) runImageGeneration(imgPrompt);
            return;
        }

        if (!runtime.isReady()) {
            Toast.makeText(this, "Loading Qwen4-35B-A3B first...", Toast.LENGTH_SHORT).show();
            startQwen4Engine();
            return;
        }

        emptyHero.setVisibility(View.GONE);
        promptInput.setText("");
        generating = true;
        btnSend.setText("■");
        btnSend.setBackground(roundedBox(COL_RED, COL_RED, dp(20)));

        addBubble(text, true);
        chatHistory.add(new ChatExporter.ChatTurn("You", text, null, null));
        final BubbleViews assistantBubble = addBubble("Thinking...", false);

        executor.execute(() -> {
            Qwen4Tokenizer tok = runtime.getTokenizer();
            if (!hasSystemPrompt) {
                for (int id : Qwen4Tokenizer.ROLE_SYSTEM) conversationTokens.add(id);
                conversationTokens.addAll(tok.encode(
                        "You are Qwen4, a helpful, concise local AI assistant running on a " + DEVICE_FULL + "."));
                conversationTokens.add(Qwen4Tokenizer.IM_END);
                conversationTokens.add(Qwen4Tokenizer.NL);
                hasSystemPrompt = true;
            }
            for (int id : Qwen4Tokenizer.ROLE_USER) conversationTokens.add(id);
            conversationTokens.addAll(tok.encode(text));
            conversationTokens.add(Qwen4Tokenizer.IM_END);
            conversationTokens.add(Qwen4Tokenizer.NL);
            for (int id : Qwen4Tokenizer.ROLE_ASSIST) conversationTokens.add(id);

            runtime.generate(new ArrayList<>(conversationTokens), 512, new Qwen4Runtime.StreamListener() {
                @Override
                public void onPrefill(int promptTokens, int reusedTokens, double prefillSec) {
                    runOnUiThread(() -> assistantBubble.meta.setText(
                            String.format(Locale.US, "Prefill %.1fs...", prefillSec)));
                }

                @Override
                public void onTextUpdate(String fullAssistantText) {
                    runOnUiThread(() -> {
                        assistantBubble.body.setText(fullAssistantText);
                        scrollToBottom();
                    });
                }

                @Override
                public void onDone(String fullAssistantText, List<Integer> generatedIds, Qwen4Runtime.GenStats stats) {
                    conversationTokens.addAll(generatedIds);
                    conversationTokens.add(Qwen4Tokenizer.IM_END);
                    conversationTokens.add(Qwen4Tokenizer.NL);

                    final String reply = fullAssistantText.isEmpty() ? "(empty response)" : fullAssistantText;
                    final boolean wasCancelled = runtime.wasCancelled();
                    final String metaStr = String.format(Locale.US,
                            "%.1f tok/s · %d tokens%s",
                            stats.tokPerSec(), stats.generatedTokens, wasCancelled ? " (stopped)" : "");
                    chatHistory.add(new ChatExporter.ChatTurn("Assistant", reply, null, metaStr));
                    runOnUiThread(() -> {
                        assistantBubble.body.setText(reply);
                        assistantBubble.meta.setText(metaStr);
                        finishGenUi();
                        if (!wasCancelled) speakText(reply);
                    });
                }

                @Override
                public void onError(String message) {
                    runOnUiThread(() -> {
                        assistantBubble.body.setText("Error: " + message);
                        assistantBubble.body.setTextColor(COL_RED);
                        finishGenUi();
                    });
                }
            });
        });
    }

    private void runImageGeneration(String prompt) {
        File model = ImageGenRuntime.findInstalledModel(selectedImageModelKey);
        if (model == null) {
            showImageGenDialog();
            return;
        }
        emptyHero.setVisibility(View.GONE);
        addBubble("/imagine " + prompt, true);
        chatHistory.add(new ChatExporter.ChatTurn("You", "/imagine " + prompt, null, null));
        final BubbleViews statusBubble = addBubble("Generating 512×512 image...", false);
        statusBubble.meta.setText(model.getName());

        imageExecutor.execute(() -> imageRuntime.generate(
                getApplicationContext(), model, prompt, 512, 512, 0, new ImageGenRuntime.GenListener() {
                    @Override
                    public void onProgress(String statusLine) {
                        runOnUiThread(() -> statusBubble.meta.setText(statusLine));
                    }

                    @Override
                    public void onComplete(File imageFile, double elapsedSec, int steps, int width, int height) {
                        Bitmap bmp = BitmapFactory.decodeFile(imageFile.getAbsolutePath());
                        final String metaStr = String.format(Locale.US,
                                "%d×%d · %d step%s · %.1fs · Saved to %s",
                                width, height, steps, steps > 1 ? "s" : "", elapsedSec, imageFile.getParent());
                        chatHistory.add(new ChatExporter.ChatTurn("Assistant", prompt, imageFile.getAbsolutePath(), metaStr));
                        runOnUiThread(() -> {
                            statusBubble.body.setText(prompt);
                            if (bmp != null) {
                                ImageView iv = new ImageView(MainActivity.this);
                                iv.setImageBitmap(bmp);
                                iv.setAdjustViewBounds(true);
                                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                                LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(dp(264), dp(264));
                                ivLp.topMargin = dp(8);
                                statusBubble.bubble.addView(iv, 1, ivLp);

                                LinearLayout imgActions = new LinearLayout(MainActivity.this);
                                imgActions.setOrientation(LinearLayout.HORIZONTAL);
                                imgActions.setPadding(0, dp(8), 0, dp(2));

                                Button btnSaveCopy = makePillBtn("⬇ Download to Downloads", COL_ACCENT_DARK, Color.WHITE, dp(10));
                                btnSaveCopy.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                                btnSaveCopy.setOnClickListener(v -> imageExecutor.execute(() -> {
                                    try {
                                        File dst = ChatExporter.copyFileToDir(imageFile, new File("/sdcard/Download"));
                                        MediaScannerConnection.scanFile(getApplicationContext(),
                                                new String[] { dst.getAbsolutePath() }, null, null);
                                        runOnUiThread(() -> Toast.makeText(MainActivity.this,
                                                "Downloaded: " + dst.getAbsolutePath(), Toast.LENGTH_LONG).show());
                                    } catch (Exception ex) {
                                        runOnUiThread(() -> Toast.makeText(MainActivity.this,
                                                "Save failed: " + ex.getMessage(), Toast.LENGTH_LONG).show());
                                    }
                                }));
                                LinearLayout.LayoutParams a1 = new LinearLayout.LayoutParams(
                                        LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
                                a1.rightMargin = dp(6);
                                imgActions.addView(btnSaveCopy, a1);

                                Button btnFolder = makePillBtn("📁 Auto-Save Folder", COL_CARD, COL_TEXT_MUTED, dp(10));
                                btnFolder.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
                                btnFolder.setOnClickListener(v -> showSaveLocationsDialog());
                                imgActions.addView(btnFolder);

                                statusBubble.bubble.addView(imgActions, 2);
                            }
                            statusBubble.meta.setText(metaStr);
                            scrollToBottom();
                        });
                    }

                    @Override
                    public void onError(String message) {
                        runOnUiThread(() -> {
                            statusBubble.body.setText("Image Error: " + message);
                            statusBubble.body.setTextColor(COL_RED);
                            scrollToBottom();
                        });
                    }
                }));
    }

    private void finishGenUi() {
        generating = false;
        btnSend.setText("↑");
        btnSend.setBackground(roundedBox(COL_ACCENT, COL_ACCENT, dp(20)));
        scrollToBottom();
    }

    /* ==================== UI HELPERS ==================== */

    private static class BubbleViews {
        LinearLayout bubble;
        TextView body;
        TextView meta;
    }

    private BubbleViews addBubble(String text, boolean isUser) {
        LinearLayout row = new LinearLayout(this);
        row.setOrientation(LinearLayout.HORIZONTAL);
        row.setGravity(isUser ? Gravity.END : Gravity.START);
        LinearLayout.LayoutParams rowLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        rowLp.bottomMargin = dp(12);

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(roundedBox(
                isUser ? COL_ACCENT_DARK : COL_SURFACE,
                isUser ? COL_ACCENT : COL_BORDER,
                dp(18)));
        bubble.setPadding(dp(14), dp(10), dp(14), dp(10));

        TextView body = new TextView(this);
        body.setText(text);
        body.setTextColor(isUser ? Color.WHITE : COL_TEXT);
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        body.setLineSpacing(dp(3), 1.0f);
        body.setTextIsSelectable(true);
        body.setMaxWidth((int) (getResources().getDisplayMetrics().widthPixels * 0.82f));
        bubble.addView(body);

        TextView meta = new TextView(this);
        meta.setTextColor(COL_TEXT_MUTED);
        meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        meta.setPadding(0, dp(4), 0, 0);
        if (!isUser) bubble.addView(meta);

        row.addView(bubble);
        chatContainer.addView(row, rowLp);
        scrollToBottom();

        BubbleViews bv = new BubbleViews();
        bv.bubble = bubble;
        bv.body = body;
        bv.meta = meta;
        return bv;
    }

    private LinearLayout makeDialogContainer() {
        LinearLayout box = new LinearLayout(this);
        box.setOrientation(LinearLayout.VERTICAL);
        box.setPadding(dp(20), dp(14), dp(20), dp(8));
        return box;
    }

    private Button makeIconBtn(String glyph, int color) {
        Button b = new Button(this);
        b.setText(glyph);
        b.setTextColor(color);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 19f);
        b.setBackground(roundedBox(COL_SURFACE, COL_BORDER, dp(12)));
        b.setPadding(0, 0, 0, 0);
        b.setMinWidth(dp(40));
        b.setMinimumWidth(dp(40));
        b.setMinHeight(dp(40));
        b.setMinimumHeight(dp(40));
        return b;
    }

    private Button makeCircleBtn(String glyph, int bg, int fg) {
        Button b = new Button(this);
        b.setText(glyph);
        b.setTextColor(fg);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setBackground(roundedBox(bg, bg, dp(20)));
        b.setPadding(0, 0, 0, 0);
        b.setMinWidth(0);
        b.setMinimumWidth(0);
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        return b;
    }

    private Button makePillBtn(String label, int bg, int fg, int radiusPx) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(fg);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        b.setBackground(roundedBox(bg, bg, radiusPx));
        b.setPadding(dp(14), dp(8), dp(14), dp(8));
        b.setMinHeight(0);
        b.setMinimumHeight(0);
        return b;
    }

    private GradientDrawable roundedBox(int fill, int stroke, int radiusPx) {
        GradientDrawable d = new GradientDrawable();
        d.setColor(fill);
        d.setCornerRadius(radiusPx);
        d.setStroke(dp(1), stroke);
        return d;
    }

    private void scrollToBottom() {
        chatScroll.post(() -> chatScroll.fullScroll(ScrollView.FOCUS_DOWN));
    }

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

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
