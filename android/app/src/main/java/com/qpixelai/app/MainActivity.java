package com.qpixelai.app;

import android.app.Activity;
import android.content.Intent;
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
import android.util.TypedValue;
import android.view.Gravity;
import android.view.View;
import android.view.Window;
import android.view.WindowInsets;
import android.widget.Button;
import android.widget.EditText;
import android.widget.ImageView;
import android.widget.LinearLayout;
import android.widget.ProgressBar;
import android.widget.ScrollView;
import android.widget.TextView;

import java.io.File;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;

public class MainActivity extends Activity {
    private static final int COL_BG          = 0xFF0B0E14;
    private static final int COL_SURFACE     = 0xFF141923;
    private static final int COL_CARD        = 0xFF1A2130;
    private static final int COL_BORDER      = 0xFF283247;
    private static final int COL_ACCENT      = 0xFF3B82F6;
    private static final int COL_ACCENT_DARK = 0xFF1D4ED8;
    private static final int COL_GREEN       = 0xFF10B981;
    private static final int COL_AMBER       = 0xFFF59E0B;
    private static final int COL_RED         = 0xFFEF4444;
    private static final int COL_TEXT        = 0xFFF1F5F9;
    private static final int COL_TEXT_MUTED  = 0xFF94A3B8;

    private final Qwen4Runtime runtime = new Qwen4Runtime();
    private final ImageGenRuntime imageRuntime = new ImageGenRuntime();
    private OpenAiServer apiServer;
    private final ExecutorService executor = Executors.newSingleThreadExecutor();
    private final ExecutorService imageExecutor = Executors.newSingleThreadExecutor();

    /* Multi-turn conversation token history (Qwen4 chat template) */
    private final List<Integer> conversationTokens = new ArrayList<>();
    private boolean hasSystemPrompt = false;
    private volatile boolean generating = false;
    private volatile boolean downloadingModel = false;

    private TextView statusPill;
    private Button btnApiToggle;
    private Button btnImgToggle;
    private TextView telemetryBar;
    private LinearLayout setupCard;
    private LinearLayout apiCard;
    private LinearLayout imgCard;
    private TextView imgStatusText;
    private ProgressBar imgDownloadProgress;
    private Button btnDlSdxs;
    private Button btnDlTurbo;
    private EditText imgPromptInput;
    private Button btnGenImg;
    private EditText apiPortInput;
    private EditText apiKeyInput;
    private Button btnStartStopApi;
    private TextView apiStatusText;
    private TextView setupStorageText;
    private Button btnGrantStorage;
    private TextView setupPackText;
    private ProgressBar loadSpinner;
    private Button btnLoadQwen4;

    private ScrollView chatScroll;
    private LinearLayout chatContainer;
    private EditText promptInput;
    private Button btnSend;

    @Override
    protected void onCreate(Bundle savedInstanceState) {
        super.onCreate(savedInstanceState);
        apiServer = new OpenAiServer(getApplicationContext(), runtime, imageRuntime, "Pixel 11 Pro (Tensor G6)");

        Window w = getWindow();
        w.setStatusBarColor(COL_BG);
        w.setNavigationBarColor(COL_BG);

        LinearLayout root = new LinearLayout(this);
        root.setOrientation(LinearLayout.VERTICAL);
        root.setBackgroundColor(COL_BG);

        /* Respect Pixel 11 Pro camera cutout, status bar, nav bar, and IME keyboard */
        root.setOnApplyWindowInsetsListener((v, insets) -> {
            if (Build.VERSION.SDK_INT >= 30) {
                android.graphics.Insets sys = insets.getInsets(
                        WindowInsets.Type.systemBars() | WindowInsets.Type.ime());
                v.setPadding(sys.left, sys.top, sys.right, sys.bottom);
            }
            return insets;
        });

        /* ==================== TOP HEADER ==================== */
        LinearLayout header = new LinearLayout(this);
        header.setOrientation(LinearLayout.HORIZONTAL);
        header.setGravity(Gravity.CENTER_VERTICAL);
        header.setBackgroundColor(COL_SURFACE);
        header.setPadding(dp(16), dp(12), dp(16), dp(12));

        LinearLayout titleCol = new LinearLayout(this);
        titleCol.setOrientation(LinearLayout.VERTICAL);

        TextView title = new TextView(this);
        title.setText("QAI-P11");
        title.setTextColor(COL_TEXT);
        title.setTextSize(TypedValue.COMPLEX_UNIT_SP, 20f);
        title.setTypeface(Typeface.DEFAULT_BOLD);
        titleCol.addView(title);

        TextView subtitle = new TextView(this);
        subtitle.setText("Qwen4-35B-A3B · Pixel 11 Pro");
        subtitle.setTextColor(COL_TEXT_MUTED);
        subtitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        titleCol.addView(subtitle);

        header.addView(titleCol, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        statusPill = new TextView(this);
        statusPill.setText("● Setup");
        statusPill.setTextColor(COL_AMBER);
        statusPill.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        statusPill.setTypeface(Typeface.DEFAULT_BOLD);
        statusPill.setPadding(dp(10), dp(5), dp(10), dp(5));
        statusPill.setBackground(roundedBox(0xFF262218, COL_AMBER, dp(16)));
        statusPill.setOnClickListener(v -> toggleSetupCard());
        header.addView(statusPill);

        Button btnNew = makePillButton("New", COL_CARD, COL_TEXT, dp(12));
        LinearLayout.LayoutParams newLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        newLp.leftMargin = dp(6);
        btnNew.setOnClickListener(v -> resetConversation());
        header.addView(btnNew, newLp);

        btnApiToggle = makePillButton("API", COL_CARD, COL_TEXT, dp(12));
        LinearLayout.LayoutParams apiLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        apiLp.leftMargin = dp(6);
        btnApiToggle.setOnClickListener(v -> toggleApiCard());
        header.addView(btnApiToggle, apiLp);

        btnImgToggle = makePillButton("Img", COL_CARD, COL_TEXT, dp(12));
        LinearLayout.LayoutParams imgLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.WRAP_CONTENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        imgLp.leftMargin = dp(6);
        btnImgToggle.setOnClickListener(v -> toggleImgCard());
        header.addView(btnImgToggle, imgLp);

        root.addView(header);

        /* ==================== TELEMETRY STRIP ==================== */
        telemetryBar = new TextView(this);
        telemetryBar.setText("On-Device Qwen4-35B-A3B · Tap Load below to start");
        telemetryBar.setTextColor(COL_TEXT_MUTED);
        telemetryBar.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11.5f);
        telemetryBar.setBackgroundColor(0xFF10141D);
        telemetryBar.setPadding(dp(16), dp(7), dp(16), dp(7));
        root.addView(telemetryBar);

        /* ==================== OPENAI API SERVER CARD ==================== */
        apiCard = new LinearLayout(this);
        apiCard.setOrientation(LinearLayout.VERTICAL);
        apiCard.setBackground(roundedBox(COL_CARD, COL_BORDER, dp(16)));
        apiCard.setPadding(dp(16), dp(14), dp(16), dp(14));
        apiCard.setVisibility(View.GONE);
        LinearLayout.LayoutParams apiCardLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        apiCardLp.setMargins(dp(14), dp(10), dp(14), dp(4));

        TextView apiTitle = new TextView(this);
        apiTitle.setText("OpenAI-Compatible API Endpoint");
        apiTitle.setTextColor(COL_TEXT);
        apiTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        apiTitle.setTypeface(Typeface.DEFAULT_BOLD);
        apiCard.addView(apiTitle);

        apiStatusText = new TextView(this);
        apiStatusText.setText("Server stopped · Leave API key blank for open access");
        apiStatusText.setTextColor(COL_TEXT_MUTED);
        apiStatusText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        apiStatusText.setPadding(0, dp(4), 0, dp(10));
        apiStatusText.setTextIsSelectable(true);
        apiCard.addView(apiStatusText);

        LinearLayout apiFields = new LinearLayout(this);
        apiFields.setOrientation(LinearLayout.HORIZONTAL);

        apiPortInput = new EditText(this);
        apiPortInput.setText("8080");
        apiPortInput.setHint("Port");
        apiPortInput.setHintTextColor(0xFF64748B);
        apiPortInput.setTextColor(COL_TEXT);
        apiPortInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        apiPortInput.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        apiPortInput.setPadding(dp(12), dp(8), dp(12), dp(8));
        LinearLayout.LayoutParams portLp = new LinearLayout.LayoutParams(dp(84), LinearLayout.LayoutParams.WRAP_CONTENT);
        portLp.rightMargin = dp(8);
        apiFields.addView(apiPortInput, portLp);

        apiKeyInput = new EditText(this);
        apiKeyInput.setHint("Optional API key (blank = no auth)");
        apiKeyInput.setHintTextColor(0xFF64748B);
        apiKeyInput.setTextColor(COL_TEXT);
        apiKeyInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 14f);
        apiKeyInput.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        apiKeyInput.setPadding(dp(12), dp(8), dp(12), dp(8));
        apiFields.addView(apiKeyInput, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout.LayoutParams fieldsLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        fieldsLp.bottomMargin = dp(10);
        apiCard.addView(apiFields, fieldsLp);

        btnStartStopApi = makePillButton("Enable OpenAI API Server", COL_ACCENT, Color.WHITE, dp(10));
        btnStartStopApi.setPadding(dp(14), dp(10), dp(14), dp(10));
        btnStartStopApi.setOnClickListener(v -> toggleApiServer());
        apiCard.addView(btnStartStopApi, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        root.addView(apiCard, apiCardLp);

        /* ==================== IMAGE GENERATION CARD ==================== */
        imgCard = new LinearLayout(this);
        imgCard.setOrientation(LinearLayout.VERTICAL);
        imgCard.setBackground(roundedBox(COL_CARD, COL_BORDER, dp(16)));
        imgCard.setPadding(dp(16), dp(14), dp(16), dp(14));
        imgCard.setVisibility(View.GONE);
        LinearLayout.LayoutParams imgCardLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        imgCardLp.setMargins(dp(14), dp(10), dp(14), dp(4));

        TextView imgTitle = new TextView(this);
        imgTitle.setText("On-Device Image Generation (CPU)");
        imgTitle.setTextColor(COL_TEXT);
        imgTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15.5f);
        imgTitle.setTypeface(Typeface.DEFAULT_BOLD);
        imgCard.addView(imgTitle);

        imgStatusText = new TextView(this);
        imgStatusText.setText("Checking installed diffusion models...");
        imgStatusText.setTextColor(COL_TEXT_MUTED);
        imgStatusText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        imgStatusText.setPadding(0, dp(4), 0, dp(8));
        imgCard.addView(imgStatusText);

        imgDownloadProgress = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        imgDownloadProgress.setMax(100);
        imgDownloadProgress.setVisibility(View.GONE);
        LinearLayout.LayoutParams dlProgLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
        dlProgLp.bottomMargin = dp(8);
        imgCard.addView(imgDownloadProgress, dlProgLp);

        LinearLayout dlRow = new LinearLayout(this);
        dlRow.setOrientation(LinearLayout.HORIZONTAL);
        btnDlSdxs = makePillButton("SDXS-512 (683MB·1-step)", COL_ACCENT_DARK, Color.WHITE, dp(10));
        btnDlSdxs.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        btnDlSdxs.setOnClickListener(v -> startModelDownload(ImageGenRuntime.SDXS_URL, ImageGenRuntime.SDXS_FILENAME));
        LinearLayout.LayoutParams dl1Lp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        dl1Lp.rightMargin = dp(6);
        dlRow.addView(btnDlSdxs, dl1Lp);

        btnDlTurbo = makePillButton("SD-Turbo (1.8GB·4-step)", COL_SURFACE, COL_TEXT, dp(10));
        btnDlTurbo.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12f);
        btnDlTurbo.setOnClickListener(v -> startModelDownload(ImageGenRuntime.SDTURBO_URL, ImageGenRuntime.SDTURBO_FILENAME));
        dlRow.addView(btnDlTurbo, new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f));

        LinearLayout.LayoutParams dlRowLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        dlRowLp.bottomMargin = dp(10);
        imgCard.addView(dlRow, dlRowLp);

        LinearLayout imgInputRow = new LinearLayout(this);
        imgInputRow.setOrientation(LinearLayout.HORIZONTAL);
        imgPromptInput = new EditText(this);
        imgPromptInput.setHint("Describe an image (or use /imagine in chat)...");
        imgPromptInput.setHintTextColor(0xFF64748B);
        imgPromptInput.setTextColor(COL_TEXT);
        imgPromptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13.5f);
        imgPromptInput.setBackground(roundedBox(COL_BG, COL_BORDER, dp(10)));
        imgPromptInput.setPadding(dp(12), dp(8), dp(12), dp(8));
        LinearLayout.LayoutParams imgInLp = new LinearLayout.LayoutParams(0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        imgInLp.rightMargin = dp(8);
        imgInputRow.addView(imgPromptInput, imgInLp);

        btnGenImg = makePillButton("Generate", COL_ACCENT, Color.WHITE, dp(10));
        btnGenImg.setOnClickListener(v -> {
            String p = imgPromptInput.getText().toString().trim();
            if (!p.isEmpty()) {
                imgPromptInput.setText("");
                imgCard.setVisibility(View.GONE);
                runImageGeneration(p);
            }
        });
        imgInputRow.addView(btnGenImg);
        imgCard.addView(imgInputRow);

        root.addView(imgCard, imgCardLp);

        /* ==================== MODEL SETUP CARD ==================== */
        setupCard = new LinearLayout(this);
        setupCard.setOrientation(LinearLayout.VERTICAL);
        setupCard.setBackground(roundedBox(COL_CARD, COL_BORDER, dp(16)));
        setupCard.setPadding(dp(16), dp(16), dp(16), dp(16));
        LinearLayout.LayoutParams cardLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        cardLp.setMargins(dp(14), dp(12), dp(14), dp(8));

        TextView cardTitle = new TextView(this);
        cardTitle.setText("Model Setup — Qwen4-35B-A3B");
        cardTitle.setTextColor(COL_TEXT);
        cardTitle.setTextSize(TypedValue.COMPLEX_UNIT_SP, 16f);
        cardTitle.setTypeface(Typeface.DEFAULT_BOLD);
        setupCard.addView(cardTitle);

        TextView cardDesc = new TextView(this);
        cardDesc.setText("Loads your quantized 35B Qwen4 model pack directly from:\n"
                + Qwen4Runtime.DEFAULT_PACK_DIR);
        cardDesc.setTextColor(COL_TEXT_MUTED);
        cardDesc.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        cardDesc.setPadding(0, dp(4), 0, dp(10));
        setupCard.addView(cardDesc);

        setupStorageText = new TextView(this);
        setupStorageText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        setupStorageText.setPadding(0, dp(2), 0, dp(6));
        setupCard.addView(setupStorageText);

        btnGrantStorage = makePillButton("Grant Storage Access", COL_AMBER, 0xFF0B0E14, dp(10));
        btnGrantStorage.setOnClickListener(v -> requestAllFilesPermission());
        LinearLayout.LayoutParams grantLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT);
        grantLp.bottomMargin = dp(10);
        setupCard.addView(btnGrantStorage, grantLp);

        setupPackText = new TextView(this);
        setupPackText.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        setupPackText.setPadding(0, dp(2), 0, dp(12));
        setupCard.addView(setupPackText);

        loadSpinner = new ProgressBar(this, null, android.R.attr.progressBarStyleHorizontal);
        loadSpinner.setIndeterminate(true);
        loadSpinner.setVisibility(View.GONE);
        LinearLayout.LayoutParams spLp = new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, dp(6));
        spLp.bottomMargin = dp(10);
        setupCard.addView(loadSpinner, spLp);

        btnLoadQwen4 = makePillButton("Load Qwen4-35B-A3B", COL_ACCENT, Color.WHITE, dp(12));
        btnLoadQwen4.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        btnLoadQwen4.setPadding(dp(16), dp(12), dp(16), dp(12));
        btnLoadQwen4.setOnClickListener(v -> startQwen4Engine());
        setupCard.addView(btnLoadQwen4, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, LinearLayout.LayoutParams.WRAP_CONTENT));

        root.addView(setupCard, cardLp);

        /* ==================== CHAT LIST ==================== */
        chatScroll = new ScrollView(this);
        chatScroll.setFillViewport(true);
        chatContainer = new LinearLayout(this);
        chatContainer.setOrientation(LinearLayout.VERTICAL);
        chatContainer.setPadding(dp(14), dp(8), dp(14), dp(12));
        chatScroll.addView(chatContainer);
        root.addView(chatScroll, new LinearLayout.LayoutParams(
                LinearLayout.LayoutParams.MATCH_PARENT, 0, 1f));

        /* ==================== COMPOSER BAR ==================== */
        LinearLayout composerWrap = new LinearLayout(this);
        composerWrap.setOrientation(LinearLayout.HORIZONTAL);
        composerWrap.setGravity(Gravity.CENTER_VERTICAL);
        composerWrap.setBackgroundColor(COL_SURFACE);
        composerWrap.setPadding(dp(12), dp(10), dp(12), dp(10));

        promptInput = new EditText(this);
        promptInput.setHint("Message Qwen4-35B-A3B...");
        promptInput.setHintTextColor(0xFF64748B);
        promptInput.setTextColor(COL_TEXT);
        promptInput.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        promptInput.setBackground(roundedBox(COL_BG, COL_BORDER, dp(22)));
        promptInput.setPadding(dp(16), dp(10), dp(16), dp(10));
        promptInput.setMaxLines(4);
        LinearLayout.LayoutParams inpLp = new LinearLayout.LayoutParams(
                0, LinearLayout.LayoutParams.WRAP_CONTENT, 1f);
        inpLp.rightMargin = dp(8);
        composerWrap.addView(promptInput, inpLp);

        btnSend = makePillButton("Send", COL_ACCENT, Color.WHITE, dp(22));
        btnSend.setPadding(dp(18), dp(10), dp(18), dp(10));
        btnSend.setOnClickListener(v -> onSendClicked());
        composerWrap.addView(btnSend);

        root.addView(composerWrap);
        setContentView(root);

        refreshSetupStatus();
    }

    @Override
    protected void onResume() {
        super.onResume();
        refreshSetupStatus();
    }

    private boolean hasAllFilesAccess() {
        if (Build.VERSION.SDK_INT >= 30) {
            return Environment.isExternalStorageManager();
        }
        return true;
    }

    private void requestAllFilesPermission() {
        if (Build.VERSION.SDK_INT >= 30) {
            try {
                Intent i = new Intent(Settings.ACTION_MANAGE_APP_ALL_FILES_ACCESS_PERMISSION,
                        Uri.parse("package:" + getPackageName()));
                startActivity(i);
            } catch (Exception e) {
                startActivity(new Intent(Settings.ACTION_MANAGE_ALL_FILES_ACCESS_PERMISSION));
            }
        }
    }

    private void refreshSetupStatus() {
        boolean permOk = hasAllFilesAccess();
        if (permOk) {
            setupStorageText.setText("✓ Step 1: Storage access granted");
            setupStorageText.setTextColor(COL_GREEN);
            btnGrantStorage.setVisibility(View.GONE);
        } else {
            setupStorageText.setText("⚠ Step 1: Grant 'All files access' so QPixelAI can read the 24 GB model pack");
            setupStorageText.setTextColor(COL_AMBER);
            btnGrantStorage.setVisibility(View.VISIBLE);
        }

        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        double gb = st.totalBytes / 1e9;
        double ramGb = Qwen4Runtime.readDeviceRamGb();
        double availGb = Qwen4Runtime.readAvailableRamGb();
        int hot = Qwen4Runtime.computeHotExperts(availGb);

        if (st.ready) {
            setupPackText.setText(String.format(Locale.US,
                    "✓ Step 2: All %d/%d Qwen4-35B-A3B files ready (%.1f GB)\n"
                    + "   RAM: %.1f GB free / %.1f GB total → %d/256 hot experts in RAM (LMKD-safe)",
                    st.foundCount, st.totalCount, gb, availGb, ramGb, hot));
            setupPackText.setTextColor(COL_GREEN);
        } else if (!permOk) {
            setupPackText.setText("○ Step 2: Waiting for storage permission to inspect qwen4-pack...");
            setupPackText.setTextColor(COL_TEXT_MUTED);
        } else {
            StringBuilder miss = new StringBuilder();
            for (int i = 0; i < Math.min(3, st.missingFiles.size()); i++) {
                if (i > 0) miss.append(", ");
                miss.append(st.missingFiles.get(i));
            }
            setupPackText.setText(String.format(Locale.US,
                    "✗ Step 2: Found %d/%d files in qwen4-pack (missing: %s)",
                    st.foundCount, st.totalCount, miss.toString()));
            setupPackText.setTextColor(COL_RED);
        }

        boolean canLoad = permOk && st.ready && !runtime.isReady();
        btnLoadQwen4.setEnabled(canLoad);
        btnLoadQwen4.setAlpha(canLoad ? 1.0f : 0.45f);
        if (runtime.isReady()) {
            btnLoadQwen4.setText("Qwen4-35B-A3B Loaded ✓");
        }
    }

    private void toggleSetupCard() {
        setupCard.setVisibility(setupCard.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE);
        refreshSetupStatus();
    }

    private void toggleApiCard() {
        apiCard.setVisibility(apiCard.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE);
    }

    private void toggleImgCard() {
        imgCard.setVisibility(imgCard.getVisibility() == View.VISIBLE ? View.GONE : View.VISIBLE);
        refreshImageModelStatus();
    }

    private void refreshImageModelStatus() {
        File f = ImageGenRuntime.findInstalledModel();
        if (f != null) {
            int steps = ImageGenRuntime.defaultStepsFor(f);
            imgStatusText.setText(String.format(Locale.US,
                    "✓ Ready: %s (%.0f MB · %d step%s · 512×512)\nTip: Type '/imagine <prompt>' in chat or generate below",
                    f.getName(), f.length() / 1e6, steps, steps > 1 ? "s" : ""));
            imgStatusText.setTextColor(COL_GREEN);
            btnImgToggle.setTextColor(COL_GREEN);
            btnGenImg.setEnabled(true);
            btnGenImg.setAlpha(1.0f);
        } else {
            imgStatusText.setText("No diffusion model found. Tap below to download a fast CPU model (~2-10s/image):");
            imgStatusText.setTextColor(COL_AMBER);
            btnGenImg.setEnabled(false);
            btnGenImg.setAlpha(0.45f);
        }
    }

    private void startModelDownload(String url, String filename) {
        if (downloadingModel) return;
        if (!hasAllFilesAccess()) {
            requestAllFilesPermission();
            return;
        }
        downloadingModel = true;
        btnDlSdxs.setEnabled(false);
        btnDlTurbo.setEnabled(false);
        imgDownloadProgress.setVisibility(View.VISIBLE);
        imgDownloadProgress.setProgress(0);
        imgStatusText.setText("Downloading " + filename + "...");
        imgStatusText.setTextColor(COL_AMBER);

        imageExecutor.execute(() -> ImageGenRuntime.downloadModel(
                url, filename, ImageGenRuntime.DEFAULT_MODELS_DIR, new ImageGenRuntime.DownloadListener() {
                    @Override
                    public void onProgress(long dl, long tot) {
                        runOnUiThread(() -> {
                            if (tot > 0) {
                                int pct = (int) ((100L * dl) / tot);
                                imgDownloadProgress.setProgress(pct);
                                imgStatusText.setText(String.format(Locale.US,
                                        "Downloading %s: %.1f / %.1f MB (%d%%)",
                                        filename, dl / 1e6, tot / 1e6, pct));
                            } else {
                                imgStatusText.setText(String.format(Locale.US,
                                        "Downloading %s: %.1f MB...", filename, dl / 1e6));
                            }
                        });
                    }

                    @Override
                    public void onComplete(File modelFile) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            btnDlSdxs.setEnabled(true);
                            btnDlTurbo.setEnabled(true);
                            imgDownloadProgress.setVisibility(View.GONE);
                            refreshImageModelStatus();
                            addSystemNotice("Downloaded " + modelFile.getName() + "! Type '/imagine <prompt>' to generate images.");
                        });
                    }

                    @Override
                    public void onError(String message) {
                        runOnUiThread(() -> {
                            downloadingModel = false;
                            btnDlSdxs.setEnabled(true);
                            btnDlTurbo.setEnabled(true);
                            imgDownloadProgress.setVisibility(View.GONE);
                            imgStatusText.setText("✗ " + message);
                            imgStatusText.setTextColor(COL_RED);
                        });
                    }
                }));
    }

    private void runImageGeneration(String prompt) {
        File model = ImageGenRuntime.findInstalledModel();
        if (model == null) {
            imgCard.setVisibility(View.VISIBLE);
            refreshImageModelStatus();
            addSystemNotice("Download SDXS-512 (683 MB) or SD-Turbo (1.85 GB) in the Img panel first.");
            return;
        }
        addBubble("/imagine " + prompt, true);
        final BubbleViews statusBubble = addBubble("Generating 512×512 image on CPU...", false);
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
                        runOnUiThread(() -> {
                            statusBubble.body.setText(prompt);
                            if (bmp != null) {
                                ImageView iv = new ImageView(MainActivity.this);
                                iv.setImageBitmap(bmp);
                                iv.setAdjustViewBounds(true);
                                iv.setScaleType(ImageView.ScaleType.FIT_CENTER);
                                LinearLayout.LayoutParams ivLp = new LinearLayout.LayoutParams(
                                        dp(260), dp(260));
                                ivLp.topMargin = dp(8);
                                statusBubble.bubble.addView(iv, 1, ivLp);
                            }
                            statusBubble.meta.setText(String.format(Locale.US,
                                    "%d×%d · %d step%s · %.1fs · Saved to Pictures/QAI/%s",
                                    width, height, steps, steps > 1 ? "s" : "", elapsedSec, imageFile.getName()));
                            telemetryBar.setText(String.format(Locale.US,
                                    "Generated %d×%d image in %.1fs (%s)", width, height, elapsedSec, model.getName()));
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

    private void toggleApiServer() {
        if (apiServer.isRunning()) {
            apiServer.stop();
            btnStartStopApi.setText("Enable OpenAI API Server");
            btnStartStopApi.setBackground(roundedBox(COL_ACCENT, COL_ACCENT, dp(10)));
            btnApiToggle.setText("API");
            btnApiToggle.setTextColor(COL_TEXT);
            btnApiToggle.setBackground(roundedBox(COL_CARD, COL_BORDER, dp(12)));
            apiStatusText.setText("Server stopped · Leave API key blank for open access");
            apiStatusText.setTextColor(COL_TEXT_MUTED);
        } else {
            int port = 8080;
            try { port = Integer.parseInt(apiPortInput.getText().toString().trim()); } catch (Exception ignored) {}
            String key = apiKeyInput.getText().toString().trim();
            try {
                apiServer.start(port, key);
                String ip = OpenAiServer.getLocalIpAddress();
                String authInfo = key.isEmpty() ? "No API key required (open)" : "Bearer API key enabled";
                btnStartStopApi.setText("Stop API Server");
                btnStartStopApi.setBackground(roundedBox(COL_RED, COL_RED, dp(10)));
                btnApiToggle.setText("API ●");
                btnApiToggle.setTextColor(COL_GREEN);
                btnApiToggle.setBackground(roundedBox(0xFF102A22, COL_GREEN, dp(12)));
                apiStatusText.setText(String.format(Locale.US,
                        "✓ Running at http://%s:%d/v1\n%s · Endpoints: /v1/chat/completions, /v1/models, /health",
                        ip, apiServer.getPort(), authInfo));
                apiStatusText.setTextColor(COL_GREEN);
            } catch (Exception e) {
                apiStatusText.setText("Failed to start server: " + e.getMessage());
                apiStatusText.setTextColor(COL_RED);
            }
        }
    }

    private void setStatus(String label, int fg, int bg) {
        runOnUiThread(() -> {
            statusPill.setText(label);
            statusPill.setTextColor(fg);
            statusPill.setBackground(roundedBox(bg, fg, dp(16)));
        });
    }

    private void startQwen4Engine() {
        Qwen4Runtime.PackStatus st = Qwen4Runtime.inspectPack(Qwen4Runtime.DEFAULT_PACK_DIR);
        if (!st.ready) {
            refreshSetupStatus();
            return;
        }

        btnLoadQwen4.setEnabled(false);
        btnLoadQwen4.setText("Loading Qwen4 tokenizer...");
        loadSpinner.setVisibility(View.VISIBLE);
        setStatus("● Loading", COL_AMBER, 0xFF262218);
        telemetryBar.setText("Loading Qwen4 BPE tokenizer & mapping 35B weights into RAM...");

        executor.execute(() -> {
            try {
                runtime.start(getApplicationContext(), st.dir, msg -> runOnUiThread(() -> {
                    btnLoadQwen4.setText(msg);
                    telemetryBar.setText(msg);
                }));

                runOnUiThread(() -> {
                    loadSpinner.setVisibility(View.GONE);
                    btnLoadQwen4.setText("Qwen4-35B-A3B Loaded ✓");
                    setupCard.setVisibility(View.GONE);
                    setStatus("● Ready", COL_GREEN, 0xFF102A22);
                    telemetryBar.setText(String.format(Locale.US,
                            "Qwen4-35B-A3B Ready · %d/256 hot experts in RAM · %.1f GB RAM",
                            runtime.getHotExperts(), runtime.getTotalRamGb()));
                    addSystemNotice("Qwen4-35B-A3B is loaded and running locally on your Pixel 11 Pro. Ask anything!");
                });
            } catch (Exception e) {
                runOnUiThread(() -> {
                    loadSpinner.setVisibility(View.GONE);
                    btnLoadQwen4.setEnabled(true);
                    btnLoadQwen4.setText("Retry Load Qwen4-35B-A3B");
                    setStatus("● Error", COL_RED, 0xFF2B1418);
                    telemetryBar.setText("Load failed: " + e.getMessage());
                    addSystemNotice("Error starting Qwen4-35B-A3B:\n" + e.getMessage());
                });
            }
        });
    }

    private void resetConversation() {
        if (generating) return;
        conversationTokens.clear();
        hasSystemPrompt = false;
        chatContainer.removeAllViews();
        if (runtime.isReady()) {
            addSystemNotice("Started a new chat with Qwen4-35B-A3B.");
        }
    }

    private void onSendClicked() {
        if (generating) {
            runtime.cancelCurrent();
            return;
        }
        String text = promptInput.getText().toString().trim();
        if (text.isEmpty()) return;

        if (text.startsWith("/imagine ") || text.startsWith("/img ")) {
            String imgPrompt = text.substring(text.indexOf(' ') + 1).trim();
            promptInput.setText("");
            if (!imgPrompt.isEmpty()) runImageGeneration(imgPrompt);
            return;
        }

        if (!runtime.isReady()) {
            setupCard.setVisibility(View.VISIBLE);
            addSystemNotice("Tap 'Load Qwen4-35B-A3B' above first so the model is loaded into RAM.");
            return;
        }

        promptInput.setText("");
        generating = true;
        btnSend.setText("Stop");
        btnSend.setBackground(roundedBox(COL_RED, COL_RED, dp(22)));

        addBubble(text, true);
        final BubbleViews assistantBubble = addBubble("Thinking...", false);

        executor.execute(() -> {
            Qwen4Tokenizer tok = runtime.getTokenizer();
            if (!hasSystemPrompt) {
                for (int id : Qwen4Tokenizer.ROLE_SYSTEM) conversationTokens.add(id);
                conversationTokens.addAll(tok.encode("You are Qwen4, a helpful, concise AI assistant running locally on a Pixel 11 Pro."));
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
                    runOnUiThread(() -> {
                        assistantBubble.meta.setText(String.format(Locale.US,
                                "Prefilled %d tok (reused %d) in %.2fs...", promptTokens, reusedTokens, prefillSec));
                        telemetryBar.setText(String.format(Locale.US,
                                "Generating... · Prefill %.2fs (%d tok)", prefillSec, promptTokens));
                    });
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

                    runOnUiThread(() -> {
                        assistantBubble.body.setText(fullAssistantText.isEmpty() ? "(empty response)" : fullAssistantText);
                        String metaStr = String.format(Locale.US,
                                "%.1f tok/s · %d tok · prefill %.2fs · spec %.0f%%",
                                stats.tokPerSec(), stats.generatedTokens, stats.prefillSec, stats.acceptPct());
                        assistantBubble.meta.setText(metaStr);
                        telemetryBar.setText(String.format(Locale.US,
                                "%.1f tok/s · %d/256 hot experts · spec accept %.0f%%",
                                stats.tokPerSec(), runtime.getHotExperts(), stats.acceptPct()));
                        finishGenerationUi();
                    });
                }

                @Override
                public void onError(String message) {
                    runOnUiThread(() -> {
                        assistantBubble.body.setText("Error: " + message);
                        assistantBubble.body.setTextColor(COL_RED);
                        finishGenerationUi();
                    });
                }
            });
        });
    }

    private void finishGenerationUi() {
        generating = false;
        btnSend.setText("Send");
        btnSend.setBackground(roundedBox(COL_ACCENT, COL_ACCENT, dp(22)));
        scrollToBottom();
    }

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
        rowLp.bottomMargin = dp(10);

        LinearLayout bubble = new LinearLayout(this);
        bubble.setOrientation(LinearLayout.VERTICAL);
        bubble.setBackground(roundedBox(
                isUser ? COL_ACCENT_DARK : COL_CARD,
                isUser ? COL_ACCENT : COL_BORDER,
                dp(16)));
        bubble.setPadding(dp(14), dp(10), dp(14), dp(10));

        TextView body = new TextView(this);
        body.setText(text);
        body.setTextColor(isUser ? Color.WHITE : COL_TEXT);
        body.setTextSize(TypedValue.COMPLEX_UNIT_SP, 15f);
        body.setLineSpacing(dp(2), 1.0f);
        body.setTextIsSelectable(true);
        bubble.addView(body);

        TextView meta = new TextView(this);
        meta.setTextColor(COL_TEXT_MUTED);
        meta.setTextSize(TypedValue.COMPLEX_UNIT_SP, 11f);
        meta.setPadding(0, dp(4), 0, 0);
        if (!isUser) {
            bubble.addView(meta);
        }

        int maxW = (int) (getResources().getDisplayMetrics().widthPixels * 0.84f);
        body.setMaxWidth(maxW);

        row.addView(bubble);
        chatContainer.addView(row, rowLp);
        scrollToBottom();

        BubbleViews bv = new BubbleViews();
        bv.bubble = bubble;
        bv.body = body;
        bv.meta = meta;
        return bv;
    }

    private void addSystemNotice(String msg) {
        TextView tv = new TextView(this);
        tv.setText(msg);
        tv.setTextColor(COL_TEXT_MUTED);
        tv.setTextSize(TypedValue.COMPLEX_UNIT_SP, 12.5f);
        tv.setGravity(Gravity.CENTER);
        tv.setPadding(dp(12), dp(8), dp(12), dp(8));
        chatContainer.addView(tv);
        scrollToBottom();
    }

    private void scrollToBottom() {
        chatScroll.post(() -> chatScroll.fullScroll(ScrollView.FOCUS_DOWN));
    }

    private Button makePillButton(String label, int bgColor, int textColor, int radiusPx) {
        Button b = new Button(this);
        b.setText(label);
        b.setAllCaps(false);
        b.setTextColor(textColor);
        b.setTypeface(Typeface.DEFAULT_BOLD);
        b.setTextSize(TypedValue.COMPLEX_UNIT_SP, 13f);
        b.setBackground(roundedBox(bgColor, bgColor, radiusPx));
        b.setPadding(dp(12), dp(6), dp(12), dp(6));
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

    private int dp(int v) {
        return Math.round(v * getResources().getDisplayMetrics().density);
    }

    @Override
    protected void onDestroy() {
        super.onDestroy();
        apiServer.stop();
        imageRuntime.cancel();
        runtime.stop();
        executor.shutdownNow();
        imageExecutor.shutdownNow();
    }
}
