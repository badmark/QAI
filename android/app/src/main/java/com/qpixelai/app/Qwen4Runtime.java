package com.qpixelai.app;

import android.content.Context;

import java.io.BufferedReader;
import java.io.BufferedWriter;
import java.io.ByteArrayOutputStream;
import java.io.File;
import java.io.FileReader;
import java.io.InputStreamReader;
import java.io.OutputStreamWriter;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;
import java.util.Map;

/**
 * Manages the resident ARM64 Qwen4-35B-A3B engine (`libqwen4_nord.so --serve`)
 * directly from Android's nativeLibraryDir (zero root required) against the
 * 24 GB model pack in /sdcard/Download/QPixelAI/qwen4-pack/.
 */
public class Qwen4Runtime {
    public static final String DEFAULT_PACK_DIR = "/sdcard/Download/QPixelAI/qwen4-pack";

    public static final String[] SEARCH_PACK_DIRS = new String[] {
            "/sdcard/Download/QPixelAI/qwen4-pack",
            "/sdcard/Download/QAI-S25/qwen4-pack",
            "/sdcard/Download/QAI-S24/qwen4-pack",
            "/sdcard/Download/QAI-P9/qwen4-pack",
            "/sdcard/Download/QAI-P11/qwen4-pack",
            "/sdcard/Download/QAI/qwen4-pack",
            "/sdcard/Download/qwen4-pack"
    };

    public static final String[] REQUIRED_FILES = new String[] {
            "trunk-slim.gguf",
            "qwen4-experts-nvq2-v3hi.nvq",
            "nvq-rank-chat.bin",
            "nord-mtp-h4s300.gguf",
            "mtp2-exp-q2r.gguf",
            "router-e256.gguf",
            "d4-hc.gguf",
            "d-qkv-iq4.gguf",
            "dense-qkv.gguf",
            "nord-draft-vocab.bin"
    };

    public static class PackStatus {
        public final File dir;
        public final int foundCount;
        public final int totalCount;
        public final long totalBytes;
        public final List<String> missingFiles;
        public final boolean ready;

        public PackStatus(File dir, int foundCount, int totalCount, long totalBytes, List<String> missingFiles) {
            this.dir = dir;
            this.foundCount = foundCount;
            this.totalCount = totalCount;
            this.totalBytes = totalBytes;
            this.missingFiles = missingFiles;
            this.ready = (foundCount == totalCount);
        }
    }

    public static class GenStats {
        public int promptTokens;
        public int reusedTokens;
        public double prefillSec;
        public int generatedTokens;
        public double decodeSec;
        public int drafted;
        public int accepted;

        public double tokPerSec() {
            return (decodeSec > 0.0) ? (generatedTokens / decodeSec) : 0.0;
        }

        public double acceptPct() {
            return (drafted > 0) ? (100.0 * accepted / drafted) : 0.0;
        }
    }

    public interface StreamListener {
        void onPrefill(int promptTokens, int reusedTokens, double prefillSec);
        void onTextUpdate(String fullAssistantText);
        void onDone(String fullAssistantText, List<Integer> generatedIds, GenStats stats);
        void onError(String message);
    }

    private final Object genLock = new Object();
    private Process proc;
    private BufferedWriter stdin;
    private BufferedReader stdout;
    private Qwen4Tokenizer tokenizer;
    private volatile boolean ready = false;
    private volatile boolean cancelled = false;
    private int hotExperts = 224;
    private double totalRamGb = 16.0;
    private final StringBuilder lastStderr = new StringBuilder();

    public static PackStatus inspectPack(String path) {
        PackStatus primary = inspectSinglePack(path);
        if (primary.ready) return primary;
        for (String candidate : SEARCH_PACK_DIRS) {
            if (candidate.equals(path)) continue;
            PackStatus ps = inspectSinglePack(candidate);
            if (ps.ready) return ps;
            if (ps.foundCount > primary.foundCount) primary = ps;
        }
        return primary;
    }

    private static PackStatus inspectSinglePack(String path) {
        File dir = new File(path);
        int found = 0;
        long bytes = 0;
        List<String> missing = new ArrayList<>();
        for (String name : REQUIRED_FILES) {
            File f = new File(dir, name);
            if (f.isFile() && f.length() > 0) {
                found++;
                bytes += f.length();
            } else {
                missing.add(name);
            }
        }
        return new PackStatus(dir, found, REQUIRED_FILES.length, bytes, missing);
    }

    public static double readDeviceRamGb() {
        return readMemInfoGb("MemTotal:", 16.0);
    }

    public static double readAvailableRamGb() {
        return readMemInfoGb("MemAvailable:", 8.5);
    }

    private static double readMemInfoGb(String key, double fallbackGb) {
        try (BufferedReader br = new BufferedReader(new FileReader("/proc/meminfo"))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith(key)) {
                    String[] parts = line.trim().split("\\s+");
                    if (parts.length >= 2) {
                        long kb = Long.parseLong(parts[1]);
                        return (kb * 1024.0) / 1e9;
                    }
                }
            }
        } catch (Exception ignored) {
        }
        return fallbackGb;
    }

    public static int computeHotExperts(double availRamGb) {
        return computeHotExperts(availRamGb, 48, 96);
    }

    public static int computeHotExperts(double availRamGb, int minHot, int maxHot) {
        /*
         * Size strictly from MemAvailable (NOT MemTotal) with ~5.8 GB reserved for
         * fixed dense trunk + MTP + Java heap + Android LMKD safety margin so
         * Android never OOM-kills the app. Bounds come from QaiDeviceProfile.
         */
        double slotGb = (843264.0 * 40.0) / 1e9;
        int hot = (int) Math.floor((availRamGb - 5.8) / slotGb);
        hot = (hot / 8) * 8;
        if (hot < minHot) hot = minHot;
        if (hot > maxHot) hot = maxHot;
        return hot;
    }

    public boolean isReady() {
        return ready && proc != null && proc.isAlive();
    }

    public int getHotExperts() {
        return hotExperts;
    }

    public double getTotalRamGb() {
        return totalRamGb;
    }

    public Qwen4Tokenizer getTokenizer() {
        return tokenizer;
    }

    public interface LoadProgressListener {
        void onProgress(String statusText);
    }

    public synchronized void start(Context ctx, File packDir, LoadProgressListener progressListener) throws Exception {
        stop();

        if (tokenizer == null) {
            if (progressListener != null) progressListener.onProgress("Loading Qwen4 BPE tokenizer...");
            tokenizer = Qwen4Tokenizer.loadFromAssets(ctx, "qwen4_vocab.json.gz");
        }

        File exe = new File(ctx.getApplicationInfo().nativeLibraryDir, "libqwen4_nord.so");
        if (!exe.isFile() || !exe.canExecute()) {
            throw new IllegalStateException("Bundled engine binary missing or not executable: " + exe.getAbsolutePath());
        }

        totalRamGb = readDeviceRamGb();
        double availGb = readAvailableRamGb();
        hotExperts = computeHotExperts(availGb);
        if (progressListener != null) {
            progressListener.onProgress(String.format(Locale.US,
                    "Loading 40 layers (%d/256 hot experts, %.1f GB free RAM)...", hotExperts, availGb));
        }

        int threads = Math.min(6, Math.max(4, Runtime.getRuntime().availableProcessors() - 2));

        List<String> cmd = new ArrayList<>();
        cmd.add(exe.getAbsolutePath());
        cmd.add("-m"); cmd.add("trunk-slim.gguf");
        cmd.add("-t"); cmd.add(String.valueOf(threads));
        cmd.add("--experts"); cmd.add("qwen4-experts-nvq2-v3hi.nvq");
        cmd.add("--nvq-rank"); cmd.add("nvq-rank-chat.bin");
        cmd.add("--nvq-hot"); cmd.add(String.valueOf(hotExperts));
        cmd.add("--mtp"); cmd.add("nord-mtp-h4s300.gguf");
        cmd.add("--mtp-experts"); cmd.add("mtp2-exp-q2r.gguf");
        cmd.add("--dense"); cmd.add("router-e256.gguf,d4-hc.gguf,d-qkv-iq4.gguf,dense-qkv.gguf");
        cmd.add("--vocab"); cmd.add("nord-draft-vocab.bin");
        cmd.add("--batch"); cmd.add("16");
        cmd.add("--ctx"); cmd.add("2048");
        cmd.add("--stop"); cmd.add(String.valueOf(Qwen4Tokenizer.IM_END));
        cmd.add("--sweep"); cmd.add("0:10:1:0:0.9");
        cmd.add("--serve");

        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.directory(packDir);
        Map<String, String> env = pb.environment();
        env.put("NORD_TOPK", "4");
        env.put("NORD_COLDLAST", "1");

        synchronized (lastStderr) {
            lastStderr.setLength(0);
        }

        proc = pb.start();
        stdin = new BufferedWriter(new OutputStreamWriter(proc.getOutputStream(), StandardCharsets.UTF_8));
        stdout = new BufferedReader(new InputStreamReader(proc.getInputStream(), StandardCharsets.UTF_8));

        /* Drain stderr in background and forward layer loading progress */
        final BufferedReader errReader = new BufferedReader(new InputStreamReader(proc.getErrorStream(), StandardCharsets.UTF_8));
        Thread errThread = new Thread(() -> {
            try {
                String line;
                while ((line = errReader.readLine()) != null) {
                    synchronized (lastStderr) {
                        if (lastStderr.length() > 4096) lastStderr.delete(0, 2048);
                        lastStderr.append(line).append('\n');
                    }
                    String trimmed = line.trim();
                    if (progressListener != null && !ready &&
                            (trimmed.startsWith("loaded ") || trimmed.startsWith("arena:") || trimmed.startsWith("mtp:"))) {
                        progressListener.onProgress("Qwen4: " + trimmed);
                    }
                }
            } catch (Exception ignored) {
            }
        }, "qwen4-stderr");
        errThread.setDaemon(true);
        errThread.start();

        /* Wait for "R <vocab_size>" ready line */
        String line;
        while ((line = stdout.readLine()) != null) {
            if (line.startsWith("R ")) {
                ready = true;
                return;
            }
        }

        String errDump;
        synchronized (lastStderr) {
            errDump = lastStderr.toString().trim();
        }
        stop();
        throw new IllegalStateException("Qwen4 engine exited before ready."
                + (errDump.isEmpty() ? "" : "\n" + errDump));
    }

    public void cancelCurrent() {
        cancelled = true;
    }

    public boolean wasCancelled() {
        return cancelled;
    }

    public void generate(List<Integer> promptIds, int maxNewTokens, StreamListener listener) {
        generateWithImages(promptIds, null, maxNewTokens, listener);
    }

    public void generateWithImages(List<Integer> promptIds,
                                   List<Qwen4VisionRuntime.ImageEmbedding> images,
                                   int maxNewTokens, StreamListener listener) {
        synchronized (genLock) {
            if (!isReady()) {
                listener.onError("Qwen4-35B-A3B is not loaded yet.");
                return;
            }
            cancelled = false;
            try {
                StringBuilder req = new StringBuilder(promptIds.size() * 7 + 128);
                if (images != null) {
                    for (Qwen4VisionRuntime.ImageEmbedding img : images) {
                        if (img != null && img.embFile != null && img.embFile.isFile()) {
                            req.append(img.toServeLine());
                        }
                    }
                }
                req.append("G ").append(maxNewTokens).append(' ').append(promptIds.size());
                for (int id : promptIds) {
                    req.append(' ').append(id);
                }
                req.append('\n');
                stdin.write(req.toString());
                stdin.flush();

                GenStats stats = new GenStats();
                List<Integer> genIds = new ArrayList<>();
                ByteArrayOutputStream rawUtf8 = new ByteArrayOutputStream(1024);

                String line;
                while ((line = stdout.readLine()) != null) {
                    if (line.startsWith("P ")) {
                        String[] p = line.split("\\s+");
                        if (p.length >= 4) {
                            stats.promptTokens = Integer.parseInt(p[1]);
                            stats.reusedTokens = Integer.parseInt(p[2]);
                            stats.prefillSec = Double.parseDouble(p[3]);
                            listener.onPrefill(stats.promptTokens, stats.reusedTokens, stats.prefillSec);
                        }
                    } else if (line.startsWith("T ")) {
                        String[] p = line.split("\\s+");
                        for (int i = 1; i < p.length; i++) {
                            int tid = Integer.parseInt(p[i]);
                            if (tid == Qwen4Tokenizer.IM_END) continue;
                            genIds.add(tid);
                            byte[] b = tokenizer.tokenBytes(tid);
                            if (b.length > 0) rawUtf8.write(b, 0, b.length);
                        }
                        if (!cancelled) {
                            String text = new String(rawUtf8.toByteArray(), StandardCharsets.UTF_8);
                            listener.onTextUpdate(text);
                        }
                    } else if (line.startsWith("D ")) {
                        String[] p = line.split("\\s+");
                        if (p.length >= 6) {
                            stats.generatedTokens = Integer.parseInt(p[1]);
                            stats.decodeSec = Double.parseDouble(p[2]);
                            stats.drafted = Integer.parseInt(p[4]);
                            stats.accepted = Integer.parseInt(p[5]);
                        }
                        String text = new String(rawUtf8.toByteArray(), StandardCharsets.UTF_8);
                        listener.onDone(text, genIds, stats);
                        return;
                    } else if (line.startsWith("E ")) {
                        listener.onError(line.substring(2));
                        return;
                    }
                }
                listener.onError("Engine stream closed unexpectedly.");
            } catch (Exception e) {
                listener.onError(String.format(Locale.US, "Generation error: %s", e.getMessage()));
            }
        }
    }

    public synchronized void stop() {
        ready = false;
        try { if (stdin != null) stdin.close(); } catch (Exception ignored) {}
        try { if (stdout != null) stdout.close(); } catch (Exception ignored) {}
        if (proc != null) {
            proc.destroy();
            proc = null;
        }
        stdin = null;
        stdout = null;
    }
}
