package com.qpixelai.app;

import android.os.Build;

import java.util.Locale;

/**
 * Unified runtime device profile auto-detector for QAI.
 * Replaces per-device forks (QAI-P11, QAI-P9, QAI-S25) with a single codebase
 * that detects hardware specs and applies LMKD-safe memory/CPU tuning automatically.
 */
public final class QaiDeviceProfile {
    public final String id;
    public final String brand;
    public final String shortName;
    public final String fullName;
    public final String npuLabel;
    public final int minHotExperts;
    public final int maxHotExperts;
    public final String cpuPin; /* Optional --cpus pin for asymmetric big.LITTLE/Oryon cores */

    private static volatile QaiDeviceProfile cached;

    public QaiDeviceProfile(String id, String brand, String shortName, String fullName,
                            String npuLabel, int minHotExperts, int maxHotExperts, String cpuPin) {
        this.id = id;
        this.brand = brand;
        this.shortName = shortName;
        this.fullName = fullName;
        this.npuLabel = npuLabel;
        this.minHotExperts = minHotExperts;
        this.maxHotExperts = maxHotExperts;
        this.cpuPin = (cpuPin != null) ? cpuPin : "";
    }

    public static QaiDeviceProfile detect() {
        if (cached != null) return cached;
        synchronized (QaiDeviceProfile.class) {
            if (cached != null) return cached;
            String model = safeLower(Build.MODEL);
            String device = safeLower(Build.DEVICE);
            String mfg = safeLower(Build.MANUFACTURER);
            double totalRamGb = Qwen4Runtime.readDeviceRamGb();

            if (device.contains("grizzly") || model.contains("pixel 11")) {
                cached = new QaiDeviceProfile(
                        "p11", "QAI-P11", "Pixel 11 Pro · Tensor G6",
                        "Pixel 11 Pro (Tensor G6)", "Tensor G6 EdgeTPU / LiteRT",
                        48, 96, "");
            } else if (device.contains("caiman") || model.contains("pixel 9 pro")) {
                cached = new QaiDeviceProfile(
                        "p9", "QAI-P9", "Pixel 9 Pro · Tensor G4",
                        "Pixel 9 Pro (Tensor G4)", "Tensor G4 EdgeTPU / LiteRT",
                        48, 96, "");
            } else if (device.contains("pa1q") || device.contains("pa2q") || device.contains("pa3q")
                    || model.contains("sm-s931") || model.contains("sm-s936") || model.contains("sm-s938")
                    || model.contains("s25")) {
                cached = new QaiDeviceProfile(
                        "s25", "QAI-S25", "Galaxy S25 · SD 8 Elite",
                        "Samsung Galaxy S25 (Snapdragon 8 Elite)", "Hexagon HTP / QNN",
                        24, 64, "6,7,0,1,2,3");
            } else if (device.contains("e1q") || device.contains("e2q") || device.contains("e3q")
                    || model.contains("sm-s921") || model.contains("sm-s926") || model.contains("sm-s928")
                    || model.contains("s24")) {
                cached = new QaiDeviceProfile(
                        "s24", "QAI-S24", "Galaxy S24 · SD 8 Gen 3",
                        "Samsung Galaxy S24 (Snapdragon 8 Gen 3)", "Hexagon HTP / QNN",
                        16, 32, "7,5,6,2,3,4");
            } else {
                String label = (Build.MODEL != null && !Build.MODEL.trim().isEmpty())
                        ? Build.MODEL.trim() : "Android ARM64";
                String mfgLabel = (!mfg.isEmpty() && !label.toLowerCase(Locale.US).startsWith(mfg))
                        ? (Character.toUpperCase(mfg.charAt(0)) + mfg.substring(1) + " " + label)
                        : label;
                int minHot = (totalRamGb >= 14.0) ? 48 : ((totalRamGb >= 10.0) ? 24 : 16);
                int maxHot = (totalRamGb >= 14.0) ? 96 : ((totalRamGb >= 10.0) ? 64 : 40);
                cached = new QaiDeviceProfile(
                        "generic", "QAI",
                        String.format(Locale.US, "%s · %.0f GB", label, totalRamGb),
                        String.format(Locale.US, "%s (%.0f GB RAM)", mfgLabel, totalRamGb),
                        "ARM64 NEON", minHot, maxHot, "");
            }
            return cached;
        }
    }

    public int clampHotExperts(int computed) {
        if (computed < minHotExperts) return minHotExperts;
        if (computed > maxHotExperts) return maxHotExperts;
        return computed;
    }

    private static String safeLower(String s) {
        return (s != null) ? s.toLowerCase(Locale.US) : "";
    }
}
