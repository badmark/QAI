package com.qpixelai.app;

import android.content.Context;
import android.graphics.Bitmap;
import android.graphics.BitmapFactory;

import java.io.BufferedReader;
import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.io.InputStreamReader;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.util.ArrayList;
import java.util.List;
import java.util.Locale;

/**
 * Native Qwen4-35B-A3B multimodal Vision encoder using bundled `libqai_vision.so`
 * (llama.cpp mtmd Qwen4 vision tower) + `mmproj-qwen4.gguf` + `vocab-qwen4.gguf`.
 *
 * Exits immediately after encoding so its ~0.6 GB RAM is freed before Qwen4 prefills.
 * Caches .emb files by SHA-256 hash so follow-up questions on the same image are instant.
 */
public class Qwen4VisionRuntime {
    public static final int TOK_VISION_START = 248053;
    public static final int TOK_VISION_END   = 248054;
    public static final int TOK_IMAGE_PAD    = 248056;
    public static final int DEFAULT_MAX_TOKENS = 144;

    public static class ImageEmbedding {
        public int startPos;        /* Token index of first <|image_pad|> in G request */
        public final int nx;
        public final int ny;
        public final int nEmbd;
        public final String keyHex; /* 16 hex chars (uint64) */
        public final File embFile;
        public final double encodeSec;

        public ImageEmbedding(int nx, int ny, int nEmbd, String keyHex, File embFile, double encodeSec) {
            this.nx = nx;
            this.ny = ny;
            this.nEmbd = nEmbd;
            this.keyHex = keyHex;
            this.embFile = embFile;
            this.encodeSec = encodeSec;
        }

        public int tokenCount() {
            return nx * ny;
        }

        /** Format the exact `I <start> <nx> <ny> <key> <file>` command expected by nord-r13 --serve. */
        public String toServeLine() {
            return String.format(Locale.US, "I %d %d %d %s %s\n",
                    startPos, nx, ny, keyHex, embFile.getAbsolutePath());
        }
    }

    public static boolean isVisionPackReady(File packDir) {
        if (packDir == null || !packDir.isDirectory()) return false;
        File mm = new File(packDir, "mmproj-qwen4.gguf");
        File voc = new File(packDir, "vocab-qwen4.gguf");
        return mm.isFile() && mm.length() > 100_000_000L && voc.isFile() && voc.length() > 1_000_000L;
    }

    public static String sha256Prefix16(File file) throws Exception {
        MessageDigest md = MessageDigest.getInstance("SHA-256");
        try (FileInputStream fis = new FileInputStream(file)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = fis.read(buf)) > 0) md.update(buf, 0, n);
        }
        byte[] d = md.digest();
        StringBuilder sb = new StringBuilder(16);
        for (int i = 0; i < 8; i++) {
            sb.append(String.format(Locale.US, "%02x", d[i] & 0xFF));
        }
        return sb.toString();
    }

    /** Downscales huge camera photos to max 1024px JPEG so vision encoding stays fast and low-RAM. */
    public static File prepareImageFile(Context ctx, File srcFile) throws Exception {
        BitmapFactory.Options opts = new BitmapFactory.Options();
        opts.inJustDecodeBounds = true;
        BitmapFactory.decodeFile(srcFile.getAbsolutePath(), opts);

        int maxDim = 1024;
        int sample = 1;
        while ((opts.outWidth / sample) > maxDim || (opts.outHeight / sample) > maxDim) {
            sample *= 2;
        }
        BitmapFactory.Options decOpts = new BitmapFactory.Options();
        decOpts.inSampleSize = sample;
        Bitmap bmp = BitmapFactory.decodeFile(srcFile.getAbsolutePath(), decOpts);
        if (bmp == null) throw new IllegalStateException("Could not decode image: " + srcFile.getName());

        File cacheDir = new File(ctx.getCacheDir(), "qai_vision");
        if (!cacheDir.exists()) cacheDir.mkdirs();
        File out = new File(cacheDir, "in_" + System.currentTimeMillis() + ".jpg");
        try (FileOutputStream fos = new FileOutputStream(out)) {
            bmp.compress(Bitmap.CompressFormat.JPEG, 88, fos);
        }
        bmp.recycle();
        return out;
    }

    public static ImageEmbedding encodeImage(Context ctx, File packDir, File imageFile, int maxTokens) throws Exception {
        if (!isVisionPackReady(packDir)) {
            throw new IllegalStateException("Vision weights missing (need mmproj-qwen4.gguf & vocab-qwen4.gguf in "
                    + packDir.getAbsolutePath() + ")");
        }
        File exe = new File(ctx.getApplicationInfo().nativeLibraryDir, "libqai_vision.so");
        if (!exe.isFile() || !exe.canExecute()) {
            throw new IllegalStateException("Bundled vision helper missing: " + exe.getAbsolutePath());
        }

        int useMax = (maxTokens > 0) ? maxTokens : DEFAULT_MAX_TOKENS;
        String keyHex = sha256Prefix16(imageFile);

        File embDir = new File(ctx.getCacheDir(), "qai_vision_emb");
        if (!embDir.exists()) embDir.mkdirs();
        File embFile = new File(embDir, keyHex + "-" + useMax + ".emb");

        /* Instant cache hit if this exact image was already encoded */
        if (embFile.isFile() && embFile.length() > 16) {
            try (FileInputStream fis = new FileInputStream(embFile)) {
                byte[] hdr = new byte[16];
                if (fis.read(hdr) == 16 && hdr[0] == 'N' && hdr[1] == 'V' && hdr[2] == 'E' && hdr[3] == '1') {
                    int nx = leInt(hdr, 4);
                    int ny = leInt(hdr, 8);
                    int ne = leInt(hdr, 12);
                    if (nx > 0 && ny > 0 && ne > 0) {
                        return new ImageEmbedding(nx, ny, ne, keyHex, embFile, 0.0);
                    }
                }
            }
        }

        int threads = Math.min(4, Math.max(2, Runtime.getRuntime().availableProcessors() / 2));
        List<String> cmd = new ArrayList<>();
        cmd.add(exe.getAbsolutePath());
        cmd.add(new File(packDir, "vocab-qwen4.gguf").getAbsolutePath());
        cmd.add(new File(packDir, "mmproj-qwen4.gguf").getAbsolutePath());
        cmd.add(imageFile.getAbsolutePath());
        cmd.add(embFile.getAbsolutePath());
        cmd.add(String.valueOf(useMax));
        cmd.add(String.valueOf(threads));

        ProcessBuilder pb = new ProcessBuilder(cmd);
        pb.redirectErrorStream(false);
        Process p = pb.start();

        String resultLine = "";
        try (BufferedReader br = new BufferedReader(
                new InputStreamReader(p.getInputStream(), StandardCharsets.UTF_8))) {
            String line;
            while ((line = br.readLine()) != null) {
                if (line.startsWith("OK ") || line.startsWith("ERR ")) {
                    resultLine = line.trim();
                }
            }
        }
        int rc = p.waitFor();
        if (rc != 0 || !resultLine.startsWith("OK ")) {
            throw new IllegalStateException("Vision encode failed (exit " + rc + "): " + resultLine);
        }

        String[] parts = resultLine.split("\\s+");
        int nx = Integer.parseInt(parts[1]);
        int ny = Integer.parseInt(parts[2]);
        int nEmbd = Integer.parseInt(parts[3]);
        double encSec = parts.length >= 5 ? Double.parseDouble(parts[4]) : 0.0;
        return new ImageEmbedding(nx, ny, nEmbd, keyHex, embFile, encSec);
    }

    /** Appends <|vision_start|> + (nx*ny)*<|image_pad|> + <|vision_end|> and records startPos. */
    public static void appendImageTokens(List<Integer> promptIds, ImageEmbedding emb) {
        promptIds.add(TOK_VISION_START);
        emb.startPos = promptIds.size();
        int n = emb.tokenCount();
        for (int i = 0; i < n; i++) promptIds.add(TOK_IMAGE_PAD);
        promptIds.add(TOK_VISION_END);
    }

    private static int leInt(byte[] b, int off) {
        return (b[off] & 0xFF)
                | ((b[off + 1] & 0xFF) << 8)
                | ((b[off + 2] & 0xFF) << 16)
                | ((b[off + 3] & 0xFF) << 24);
    }
}
