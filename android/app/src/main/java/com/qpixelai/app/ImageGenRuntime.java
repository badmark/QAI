package com.qpixelai.app;

import android.content.Context;
import android.media.MediaScannerConnection;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.net.HttpURLConnection;
import java.net.URL;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.concurrent.atomic.AtomicBoolean;

/**
 * Offline ARM64 CPU image generation runtime powered by stable-diffusion.cpp (`libqai_sd.so`).
 * Optimized for mobile CPUs (Pixel 11 Pro Tensor G6 & Galaxy S25 Snapdragon 8 Elite):
 *   - SDXS-512 Q8_0 (683 MB, 1 step, ~2-4s on phone CPU)
 *   - SD-Turbo Q4_0 (1.85 GB, 4 steps, ~6-12s on phone CPU)
 */
public class ImageGenRuntime {
    public static final String MODEL_KEY_SDXS    = "sdxs";
    public static final String MODEL_KEY_SDTURBO = "sdturbo";

    public static final String DEFAULT_MODELS_DIR = "/sdcard/Download/QPixelAI/models";
    public static final String ALT_MODELS_DIR     = "/sdcard/Download/QAI-S25/models";
    public static final String OUTPUT_GALLERY_DIR = "/sdcard/Pictures/QAI";

    public static final String SDXS_FILENAME = "sdxs-512-tinySDdistilled_Q8_0.gguf";
    public static final String SDXS_URL      = "https://huggingface.co/koboldcpp/imgmodel/resolve/main/sdxs-512-tinySDdistilled_Q8_0.gguf";

    public static final String SDTURBO_FILENAME = "sd_turbo_q4_0.gguf";
    public static final String SDTURBO_URL      = "https://huggingface.co/samoudi/sd-turbo-gguf/resolve/main/sd_turbo_q4_0.gguf";

    public interface DownloadListener {
        void onProgress(long downloadedBytes, long totalBytes);
        void onComplete(File modelFile);
        void onError(String message);
    }

    public interface GenListener {
        void onProgress(String statusLine);
        void onComplete(File imageFile, double elapsedSec, int steps, int width, int height);
        void onError(String message);
    }

    private volatile Process activeProc;
    private volatile boolean cancelled = false;
    private volatile String selectedModelKey = MODEL_KEY_SDXS;

    public void setSelectedModelKey(String key) {
        if (MODEL_KEY_SDTURBO.equals(key)) {
            this.selectedModelKey = MODEL_KEY_SDTURBO;
        } else {
            this.selectedModelKey = MODEL_KEY_SDXS;
        }
    }

    public String getSelectedModelKey() {
        return selectedModelKey;
    }

    public static String filenameForKey(String key) {
        return MODEL_KEY_SDTURBO.equals(key) ? SDTURBO_FILENAME : SDXS_FILENAME;
    }

    public static String urlForKey(String key) {
        return MODEL_KEY_SDTURBO.equals(key) ? SDTURBO_URL : SDXS_URL;
    }

    public static String displayNameForKey(String key) {
        return MODEL_KEY_SDTURBO.equals(key) ? "SD-Turbo (1.85 GB · 4 steps)" : "SDXS-512 (683 MB · 1 step)";
    }

    public static File findModelByKey(String key, String... searchDirs) {
        String fname = filenameForKey(key);
        for (String d : searchDirs) {
            if (d == null) continue;
            File f = new File(d, fname);
            if (f.isFile() && f.length() > 50_000_000L) return f;
        }
        return null;
    }

    public static File findInstalledModel() {
        return findInstalledModel(MODEL_KEY_SDXS);
    }

    /**
     * Strictly respects the user's selected model first!
     * Only falls back to another installed model if the selected one is not yet on disk.
     */
    public static File findInstalledModel(String preferredKey) {
        String[] dirs = new String[] { DEFAULT_MODELS_DIR, ALT_MODELS_DIR, "/sdcard/Download" };
        return findInstalledModelInDirs(preferredKey, dirs);
    }

    public static File findInstalledModelInDirs(String preferredKey, String[] dirs) {
        String primaryKey = MODEL_KEY_SDTURBO.equals(preferredKey) ? MODEL_KEY_SDTURBO : MODEL_KEY_SDXS;
        String secondaryKey = MODEL_KEY_SDTURBO.equals(primaryKey) ? MODEL_KEY_SDXS : MODEL_KEY_SDTURBO;

        File exact = findModelByKey(primaryKey, dirs);
        if (exact != null) return exact;

        File alt = findModelByKey(secondaryKey, dirs);
        if (alt != null) return alt;

        for (String d : dirs) {
            if (d == null || !d.endsWith("/models")) continue;
            File dir = new File(d);
            if (!dir.isDirectory()) continue;
            File[] files = dir.listFiles();
            if (files != null) {
                for (File f : files) {
                    if (f.isFile() && f.getName().endsWith(".gguf") && f.length() > 50_000_000L) {
                        return f;
                    }
                }
            }
        }
        return null;
    }

    public static boolean isSdxsModel(File f) {
        return f != null && f.getName().toLowerCase(Locale.US).contains("sdxs");
    }

    public static int defaultStepsFor(File f) {
        return isSdxsModel(f) ? 1 : 4;
    }

    public static List<String> buildSdCliArgs(String exePath, File modelFile, String prompt,
                                              int width, int height, int steps, int threads, String outPath) {
        int useSteps = (steps > 0) ? steps : defaultStepsFor(modelFile);
        String sampler = isSdxsModel(modelFile) ? "euler" : "euler_a";
        List<String> cmd = new ArrayList<>();
        cmd.add(exePath);
        cmd.add("-m"); cmd.add(modelFile.getAbsolutePath());
        cmd.add("-p"); cmd.add(prompt);
        cmd.add("-W"); cmd.add(String.valueOf(width));
        cmd.add("-H"); cmd.add(String.valueOf(height));
        cmd.add("--steps"); cmd.add(String.valueOf(useSteps));
        cmd.add("--cfg-scale"); cmd.add("1.0");
        cmd.add("--sampling-method"); cmd.add(sampler);
        cmd.add("--vae-tiling");
        cmd.add("-t"); cmd.add(String.valueOf(threads));
        cmd.add("-o"); cmd.add(outPath);
        return cmd;
    }

    public static void downloadModel(String urlStr, String filename, String targetDirPath,
                                     AtomicBoolean cancelFlag, DownloadListener listener) {
        HttpURLConnection conn = null;
        File partFile = null;
        try {
            File dir = new File(targetDirPath);
            if (!dir.exists() && !dir.mkdirs()) {
                listener.onError("Cannot create folder: " + targetDirPath);
                return;
            }
            File finalFile = new File(dir, filename);
            partFile = new File(dir, filename + ".part");

            conn = openWithRedirects(urlStr, 5);
            int code = conn.getResponseCode();
            if (code != 200) {
                listener.onError("HTTP " + code + " downloading " + filename);
                return;
            }
            long total = conn.getContentLengthLong();
            long downloaded = 0;
            long lastReport = 0;

            try (InputStream in = conn.getInputStream();
                 FileOutputStream out = new FileOutputStream(partFile)) {
                byte[] buf = new byte[128 * 1024];
                int n;
                while ((n = in.read(buf)) > 0) {
                    if (cancelFlag != null && cancelFlag.get()) {
                        out.close();
                        partFile.delete();
                        listener.onError("Download cancelled.");
                        return;
                    }
                    out.write(buf, 0, n);
                    downloaded += n;
                    long now = System.currentTimeMillis();
                    if (now - lastReport > 250) {
                        lastReport = now;
                        listener.onProgress(downloaded, total);
                    }
                }
            }
            conn.disconnect();
            conn = null;

            if (finalFile.exists()) finalFile.delete();
            if (!partFile.renameTo(finalFile)) {
                listener.onError("Failed to finalize " + finalFile.getAbsolutePath());
                return;
            }
            listener.onProgress(downloaded, total > 0 ? total : downloaded);
            listener.onComplete(finalFile);
        } catch (Exception e) {
            if (partFile != null && partFile.exists()) partFile.delete();
            listener.onError("Download failed: " + e.getMessage());
        } finally {
            if (conn != null) conn.disconnect();
        }
    }

    private static HttpURLConnection openWithRedirects(String urlStr, int maxRedirects) throws Exception {
        String current = urlStr;
        for (int i = 0; i <= maxRedirects; i++) {
            HttpURLConnection conn = (HttpURLConnection) new URL(current).openConnection();
            conn.setInstanceFollowRedirects(false);
            conn.setConnectTimeout(15000);
            conn.setReadTimeout(60000);
            conn.setRequestProperty("User-Agent", "QAI-Android/2.2");
            int code = conn.getResponseCode();
            if (code == 301 || code == 302 || code == 303 || code == 307 || code == 308) {
                String loc = conn.getHeaderField("Location");
                conn.disconnect();
                if (loc == null) throw new IllegalStateException("Redirect with no Location");
                if (loc.startsWith("/")) {
                    URL base = new URL(current);
                    loc = base.getProtocol() + "://" + base.getHost() + loc;
                }
                current = loc;
                continue;
            }
            return conn;
        }
        throw new IllegalStateException("Too many redirects");
    }

    public void cancel() {
        cancelled = true;
        Process p = activeProc;
        if (p != null) p.destroy();
    }

    private volatile String outputDirPath = OUTPUT_GALLERY_DIR;

    public void setOutputDirPath(String dir) {
        if (dir != null && !dir.trim().isEmpty()) {
            this.outputDirPath = dir.trim();
        } else {
            this.outputDirPath = OUTPUT_GALLERY_DIR;
        }
    }

    public String getOutputDirPath() {
        return outputDirPath;
    }

    public void generate(Context ctx, File modelFile, String prompt, int width, int height,
                         int steps, GenListener listener) {
        cancelled = false;
        if (modelFile == null || !modelFile.isFile()) {
            listener.onError("No image model found. Open Menu → Image Generation to download SDXS-512 or SD-Turbo.");
            return;
        }

        File exe = new File(ctx.getApplicationInfo().nativeLibraryDir, "libqai_sd.so");
        if (!exe.isFile() || !exe.canExecute()) {
            listener.onError("Bundled image engine missing: " + exe.getAbsolutePath());
            return;
        }

        File outDir = new File(outputDirPath);
        if (!outDir.exists()) outDir.mkdirs();
        File outFile = new File(outDir, "qai_" + System.currentTimeMillis() + ".png");

        int useSteps = (steps > 0) ? steps : defaultStepsFor(modelFile);
        int threads = Math.min(6, Math.max(4, Runtime.getRuntime().availableProcessors() - 2));
        List<String> cmd = buildSdCliArgs(exe.getAbsolutePath(), modelFile, prompt, width, height,
                useSteps, threads, outFile.getAbsolutePath());

        long t0 = System.currentTimeMillis();
        StringBuilder errLog = new StringBuilder();
        try {
            ProcessBuilder pb = new ProcessBuilder(cmd);
            pb.redirectErrorStream(true);
            Process p = pb.start();
            activeProc = p;

            try (BufferedReader br = new BufferedReader(
                    new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
                String line;
                while ((line = br.readLine()) != null) {
                    if (errLog.length() > 3000) errLog.delete(0, 1500);
                    errLog.append(line).append('\n');
                    String tr = line.trim();
                    if (tr.contains("|") || tr.contains("step") || tr.contains("sampling")
                            || tr.contains("decoding") || tr.contains("loading")) {
                        listener.onProgress(tr);
                    }
                }
            }

            int rc = p.waitFor();
            activeProc = null;
            if (cancelled) {
                listener.onError("Image generation cancelled.");
                return;
            }
            if (rc != 0 || !outFile.isFile() || outFile.length() == 0) {
                listener.onError("sd-cli failed (exit " + rc + "):\n" + errLog.toString().trim());
                return;
            }

            double elapsed = (System.currentTimeMillis() - t0) / 1000.0;
            try {
                MediaScannerConnection.scanFile(ctx, new String[] { outFile.getAbsolutePath() }, null, null);
            } catch (Exception ignored) {}
            listener.onComplete(outFile, elapsed, useSteps, width, height);
        } catch (Exception e) {
            activeProc = null;
            listener.onError("Image generation error: " + e.getMessage());
        }
    }
}
