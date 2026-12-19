package com.qpixelai.app;

import android.content.Context;
import android.content.Intent;
import android.media.MediaScannerConnection;
import android.net.Uri;

import java.io.File;
import java.io.FileOutputStream;
import java.io.InputStream;

/**
 * Extracts, saves, shares, and helps install the bundled Wear OS companion APK
 * (`assets/QAI-WearOS.apk`) directly from the phone app onto a paired Wear OS watch.
 */
public final class WearInstaller {
    public static final String WATCH_APK_NAME = "QAI-WearOS.apk";
    public static final String PUBLIC_DOWNLOAD_PATH = "/sdcard/Download/" + WATCH_APK_NAME;

    private WearInstaller() {}

    public static boolean isBundled(Context ctx) {
        try (InputStream in = ctx.getAssets().open(WATCH_APK_NAME)) {
            return in != null;
        } catch (Exception e) {
            return false;
        }
    }

    /** Extracts the bundled QAI-WearOS.apk into app internal storage (for ContentProvider & HTTP serving). */
    public static File extractToInternal(Context ctx) throws Exception {
        File dst = new File(ctx.getFilesDir(), WATCH_APK_NAME);
        try (InputStream in = ctx.getAssets().open(WATCH_APK_NAME);
             FileOutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        }
        return dst;
    }

    /** Saves a copy to /sdcard/Download/QAI-WearOS.apk for Wear Installer 2, Bugjaeger, or ADB. */
    public static File saveToDownloads(Context ctx) throws Exception {
        File dst = new File(PUBLIC_DOWNLOAD_PATH);
        File parent = dst.getParentFile();
        if (parent != null && !parent.exists()) parent.mkdirs();
        try (InputStream in = ctx.getAssets().open(WATCH_APK_NAME);
             FileOutputStream out = new FileOutputStream(dst)) {
            byte[] buf = new byte[65536];
            int n;
            while ((n = in.read(buf)) > 0) out.write(buf, 0, n);
        }
        try {
            MediaScannerConnection.scanFile(ctx, new String[] { dst.getAbsolutePath() },
                    new String[] { "application/vnd.android.package-archive" }, null);
        } catch (Exception ignored) {}
        return dst;
    }

    /**
     * Checks whether a known Wear OS wireless-ADB sideloader app is installed on the phone
     * (e.g., Wear Installer 2, Bugjaeger, Easy Fire Tools). Returns package name or null.
     */
    public static String findInstalledSideloader(Context ctx) {
        String[] candidates = new String[] {
                "org.freepoc.wearinstaller2",
                "org.freepoc.wearinstaller",
                "eu.sisik.hackendebug",
                "eu.sisik.hackendebug.full",
                "de.agondev.easyfiretools"
        };
        for (String pkg : candidates) {
            if (ctx.getPackageManager().getLaunchIntentForPackage(pkg) != null) {
                return pkg;
            }
        }
        return null;
    }

    /** Launches a detected Wear OS sideloader app directly (no generic chooser dialog). */
    public static boolean launchSideloader(Context ctx, String pkg) {
        Intent launch = ctx.getPackageManager().getLaunchIntentForPackage(pkg);
        if (launch == null) return false;
        launch.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        ctx.startActivity(launch);
        return true;
    }

    /** Opens Google Play listing for Wear Installer 2 (free, no-PC Wear OS APK installer). */
    public static void openPlayStoreWearInstaller(Context ctx) {
        try {
            ctx.startActivity(new Intent(Intent.ACTION_VIEW,
                    Uri.parse("market://details?id=org.freepoc.wearinstaller2"))
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        } catch (Exception e) {
            ctx.startActivity(new Intent(Intent.ACTION_VIEW,
                    Uri.parse("https://play.google.com/store/apps/details?id=org.freepoc.wearinstaller2"))
                    .addFlags(Intent.FLAG_ACTIVITY_NEW_TASK));
        }
    }

    /** Opens the Android Share sheet with the APK as an optional fallback. */
    public static void shareToWatch(Context ctx) throws Exception {
        extractToInternal(ctx);
        Uri uri = ApkContentProvider.uriFor(ctx.getPackageName(), WATCH_APK_NAME);
        Intent send = new Intent(Intent.ACTION_SEND);
        send.setType("application/vnd.android.package-archive");
        send.putExtra(Intent.EXTRA_STREAM, uri);
        send.putExtra(Intent.EXTRA_SUBJECT, WATCH_APK_NAME);
        send.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION);
        Intent chooser = Intent.createChooser(send, "Send Q AI Watch App to Wear OS");
        chooser.addFlags(Intent.FLAG_ACTIVITY_NEW_TASK);
        ctx.startActivity(chooser);
    }

    /** Opens an intent targeting the APK installer directly (for tools like Wear Installer 2 / Package Installer). */
    public static void openInstaller(Context ctx) throws Exception {
        extractToInternal(ctx);
        Uri uri = ApkContentProvider.uriFor(ctx.getPackageName(), WATCH_APK_NAME);
        Intent view = new Intent(Intent.ACTION_VIEW);
        view.setDataAndType(uri, "application/vnd.android.package-archive");
        view.addFlags(Intent.FLAG_GRANT_READ_URI_PERMISSION | Intent.FLAG_ACTIVITY_NEW_TASK);
        ctx.startActivity(view);
    }
}
