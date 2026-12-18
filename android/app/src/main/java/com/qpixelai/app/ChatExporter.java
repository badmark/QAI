package com.qpixelai.app;

import android.graphics.Bitmap;
import android.graphics.BitmapFactory;
import android.graphics.Canvas;
import android.graphics.Paint;
import android.graphics.Rect;
import android.graphics.Typeface;
import android.graphics.pdf.PdfDocument;

import java.io.File;
import java.io.FileInputStream;
import java.io.FileOutputStream;
import java.nio.charset.StandardCharsets;
import java.text.SimpleDateFormat;
import java.util.ArrayList;
import java.util.Date;
import java.util.List;
import java.util.Locale;

/**
 * Exports local QAI chat sessions to clean Markdown (.md) or multi-page PDF (.pdf)
 * using Android's native PdfDocument API (zero external dependencies).
 */
public class ChatExporter {
    public static final String DEFAULT_EXPORT_DIR = "/sdcard/Download/QAI/Exports";

    public static class ChatTurn {
        public final String role;       /* "You" or "Assistant" */
        public final String text;
        public final String imagePath;  /* nullable */
        public final String meta;       /* nullable */
        public final long timestampMs;

        public ChatTurn(String role, String text, String imagePath, String meta) {
            this.role = role;
            this.text = (text != null) ? text : "";
            this.imagePath = imagePath;
            this.meta = meta;
            this.timestampMs = System.currentTimeMillis();
        }
    }

    public static String timestampSlug() {
        return new SimpleDateFormat("yyyyMMdd_HHmmss", Locale.US).format(new Date());
    }

    public static File exportMarkdown(List<ChatTurn> turns, String appBrand, String deviceLabel, File outDir) throws Exception {
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new IllegalStateException("Cannot create export directory: " + outDir.getAbsolutePath());
        }
        File outFile = new File(outDir, appBrand + "_Chat_" + timestampSlug() + ".md");

        StringBuilder md = new StringBuilder(4096);
        String humanDate = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(new Date());
        md.append("# ").append(appBrand).append(" Chat Export\n\n");
        md.append("- **Device**: ").append(deviceLabel).append("\n");
        md.append("- **Model**: Qwen4-35B-A3B (On-Device)\n");
        md.append("- **Exported**: ").append(humanDate).append("\n\n");
        md.append("---\n\n");

        for (ChatTurn t : turns) {
            md.append("## ").append(t.role).append("\n\n");
            if (!t.text.isEmpty()) {
                md.append(t.text).append("\n\n");
            }
            if (t.imagePath != null && !t.imagePath.isEmpty()) {
                File img = new File(t.imagePath);
                md.append("![Generated Image](").append(img.getAbsolutePath()).append(")\n\n");
            }
            if (t.meta != null && !t.meta.isEmpty()) {
                md.append("_").append(t.meta).append("_\n\n");
            }
        }

        try (FileOutputStream fos = new FileOutputStream(outFile)) {
            fos.write(md.toString().getBytes(StandardCharsets.UTF_8));
        }
        return outFile;
    }

    public static File exportPdf(List<ChatTurn> turns, String appBrand, String deviceLabel, File outDir) throws Exception {
        if (!outDir.exists() && !outDir.mkdirs()) {
            throw new IllegalStateException("Cannot create export directory: " + outDir.getAbsolutePath());
        }
        File outFile = new File(outDir, appBrand + "_Chat_" + timestampSlug() + ".pdf");

        final int pageW = 612; /* US Letter 72 dpi */
        final int pageH = 792;
        final int margin = 44;
        final int contentW = pageW - margin * 2;
        final int bottomLimit = pageH - margin - 18;

        PdfDocument doc = new PdfDocument();
        Paint titlePaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        titlePaint.setTypeface(Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD));
        titlePaint.setTextSize(18f);
        titlePaint.setColor(0xFF0F172A);

        Paint subPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        subPaint.setTextSize(10f);
        subPaint.setColor(0xFF475569);

        Paint roleUserPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        roleUserPaint.setTypeface(Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD));
        roleUserPaint.setTextSize(12f);
        roleUserPaint.setColor(0xFF1D4ED8);

        Paint roleAiPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        roleAiPaint.setTypeface(Typeface.create(Typeface.SANS_SERIF, Typeface.BOLD));
        roleAiPaint.setTextSize(12f);
        roleAiPaint.setColor(0xFF0F172A);

        Paint bodyPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        bodyPaint.setTextSize(11f);
        bodyPaint.setColor(0xFF1E293B);

        Paint metaPaint = new Paint(Paint.ANTI_ALIAS_FLAG);
        metaPaint.setTextSize(9f);
        metaPaint.setColor(0xFF64748B);

        Paint linePaint = new Paint();
        linePaint.setColor(0xFFCBD5E1);
        linePaint.setStrokeWidth(1f);

        int pageNum = 1;
        PdfDocument.Page page = doc.startPage(new PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create());
        Canvas canvas = page.getCanvas();
        int y = margin + 14;

        String humanDate = new SimpleDateFormat("yyyy-MM-dd HH:mm:ss", Locale.US).format(new Date());
        canvas.drawText(appBrand + " — Chat Export", margin, y, titlePaint);
        y += 16;
        canvas.drawText(deviceLabel + " · Qwen4-35B-A3B · " + humanDate, margin, y, subPaint);
        y += 10;
        canvas.drawLine(margin, y, pageW - margin, y, linePaint);
        y += 18;

        for (ChatTurn t : turns) {
            if (y > bottomLimit - 36) {
                drawPageFooter(canvas, pageNum, pageW, pageH, margin, metaPaint);
                doc.finishPage(page);
                pageNum++;
                page = doc.startPage(new PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create());
                canvas = page.getCanvas();
                y = margin + 12;
            }

            Paint rp = "You".equals(t.role) ? roleUserPaint : roleAiPaint;
            canvas.drawText(t.role, margin, y, rp);
            y += 15;

            List<String> lines = wrapText(t.text, bodyPaint, contentW);
            for (String line : lines) {
                if (y > bottomLimit) {
                    drawPageFooter(canvas, pageNum, pageW, pageH, margin, metaPaint);
                    doc.finishPage(page);
                    pageNum++;
                    page = doc.startPage(new PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create());
                    canvas = page.getCanvas();
                    y = margin + 12;
                }
                canvas.drawText(line, margin, y, bodyPaint);
                y += 14;
            }

            if (t.imagePath != null && new File(t.imagePath).isFile()) {
                Bitmap bmp = BitmapFactory.decodeFile(t.imagePath);
                if (bmp != null) {
                    int thumbSize = 180;
                    if (y + thumbSize > bottomLimit) {
                        drawPageFooter(canvas, pageNum, pageW, pageH, margin, metaPaint);
                        doc.finishPage(page);
                        pageNum++;
                        page = doc.startPage(new PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create());
                        canvas = page.getCanvas();
                        y = margin + 12;
                    }
                    canvas.drawBitmap(bmp, null, new Rect(margin, y, margin + thumbSize, y + thumbSize), null);
                    bmp.recycle();
                    y += thumbSize + 10;
                }
            }

            if (t.meta != null && !t.meta.isEmpty()) {
                if (y > bottomLimit) {
                    drawPageFooter(canvas, pageNum, pageW, pageH, margin, metaPaint);
                    doc.finishPage(page);
                    pageNum++;
                    page = doc.startPage(new PdfDocument.PageInfo.Builder(pageW, pageH, pageNum).create());
                    canvas = page.getCanvas();
                    y = margin + 12;
                }
                canvas.drawText(t.meta, margin, y, metaPaint);
                y += 14;
            }
            y += 8;
        }

        drawPageFooter(canvas, pageNum, pageW, pageH, margin, metaPaint);
        doc.finishPage(page);

        try (FileOutputStream fos = new FileOutputStream(outFile)) {
            doc.writeTo(fos);
        } finally {
            doc.close();
        }
        return outFile;
    }

    public static File copyFileToDir(File srcFile, File targetDir) throws Exception {
        if (!targetDir.exists() && !targetDir.mkdirs()) {
            throw new IllegalStateException("Cannot create folder: " + targetDir.getAbsolutePath());
        }
        File dst = new File(targetDir, srcFile.getName());
        if (dst.getCanonicalPath().equals(srcFile.getCanonicalPath())) {
            return dst;
        }
        try (FileInputStream in = new FileInputStream(srcFile);
             FileOutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        }
        return dst;
    }

    private static void drawPageFooter(Canvas canvas, int pageNum, int pageW, int pageH, int margin, Paint paint) {
        canvas.drawText("Page " + pageNum, pageW - margin - 40, pageH - margin + 10, paint);
    }

    private static List<String> wrapText(String text, Paint paint, int maxWidth) {
        List<String> out = new ArrayList<>();
        if (text == null || text.isEmpty()) return out;
        String[] paragraphs = text.split("\n", -1);
        for (String para : paragraphs) {
            if (para.isEmpty()) {
                out.add("");
                continue;
            }
            String[] words = para.split(" ");
            StringBuilder line = new StringBuilder();
            for (String w : words) {
                String cand = line.length() == 0 ? w : (line + " " + w);
                if (paint.measureText(cand) <= maxWidth) {
                    line.setLength(0);
                    line.append(cand);
                } else {
                    if (line.length() > 0) {
                        out.add(line.toString());
                        line.setLength(0);
                    }
                    line.append(w);
                }
            }
            if (line.length() > 0) out.add(line.toString());
        }
        return out;
    }
}
